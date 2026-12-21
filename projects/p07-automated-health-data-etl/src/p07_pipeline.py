"""Project 7: synthetic-only ETL demonstration."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

REGIONS = ('HHOHHO', 'MANZINI', 'LUBOMBO', 'SHISELWENI')
INDICATORS = ('SYN_OPD_VISITS', 'SYN_ANC1_VISITS', 'SYN_DTP3_DOSES')


def make_synthetic(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(12):
        facility = f'SYN_FAC_{i+1:03d}'
        region = REGIONS[i // 3]
        for period in pd.period_range('2023-01', '2024-12', freq='M'):
            for ind in INDICATORS:
                baseline = {'SYN_OPD_VISITS': 115, 'SYN_ANC1_VISITS': 32, 'SYN_DTP3_DOSES': 48}[ind]
                rows.append(dict(facility_id=facility, region_code=region,
                                 period=str(period), indicator_code=ind,
                                 reported_count=int(rng.poisson(baseline)),
                                 source_revision=1, data_classification='SYNTHETIC'))
    df = pd.DataFrame(rows)
    # Deliberate defects: invalid nonnegative count and an exact duplicate.
    df.loc[0, 'reported_count'] = -3
    return pd.concat([df, df.iloc[[1]]], ignore_index=True)


def validate_and_clean(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {'facility_id', 'region_code', 'period', 'indicator_code',
                'reported_count', 'source_revision', 'data_classification'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    data = df.copy()
    errors = pd.Series('', index=data.index, dtype='object')
    def flag(mask, code):
        nonlocal errors
        errors.loc[mask] = errors.loc[mask].map(lambda previous: previous + (';' if previous else '') + code)
    flag(data['data_classification'].ne('SYNTHETIC'), 'NON_SYNTHETIC_NOT_AUTHORIZED')
    flag(~data['region_code'].isin(REGIONS), 'INVALID_REGION')
    flag(~data['indicator_code'].isin(INDICATORS), 'INVALID_INDICATOR')
    counts = pd.to_numeric(data['reported_count'], errors='coerce')
    flag(counts.isna() | counts.lt(0) | counts.mod(1).ne(0), 'INVALID_COUNT')
    periods = pd.to_datetime(data['period'] + '-01', errors='coerce')
    flag(periods.isna(), 'INVALID_PERIOD')
    keys = ['facility_id', 'indicator_code', 'period', 'source_revision']
    flag(data.duplicated(keys, keep='first'), 'DUPLICATE_BUSINESS_KEY')
    invalid = errors.ne('')
    quarantine = data.loc[invalid].copy()
    quarantine['error_codes'] = errors.loc[invalid]
    clean = data.loc[~invalid].copy()
    clean['reported_count'] = counts.loc[~invalid].astype('int64')
    return clean, quarantine


def aggregate(clean: pd.DataFrame) -> pd.DataFrame:
    return (clean.groupby(['period', 'region_code', 'indicator_code'], as_index=False)
            ['reported_count'].sum().sort_values(['period', 'region_code', 'indicator_code']).reset_index(drop=True))


def run_offline(project_dir: str | Path) -> dict:
    """Synthetic data only. Outputs are NOT observed health data."""
    project_dir = Path(project_dir)
    data_dir, out_dir = project_dir / 'data', project_dir / 'outputs'
    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = make_synthetic()
    clean, quarantine = validate_and_clean(raw)
    totals = aggregate(clean)
    raw.to_csv(data_dir / 'synthetic_facility_reports.csv', index=False)
    clean.to_csv(out_dir / 'synthetic_clean.csv', index=False)
    quarantine.to_csv(out_dir / 'synthetic_quarantine.csv', index=False)
    totals.to_csv(out_dir / 'synthetic_aggregates.csv', index=False)
    manifest = {'mode': 'SYNTHETIC_ONLY', 'g0_final': 'NOT_APPROVED',
                'live_ingestion_enabled': False, 'raw_rows': len(raw),
                'accepted_rows': len(clean), 'quarantined_rows': len(quarantine),
                'aggregate_rows': len(totals),
                'raw_sha256': hashlib.sha256(raw.to_csv(index=False).encode()).hexdigest()}
    (out_dir / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest

# ---------------------------------------------------------------------------
# Public health API ETL: PRIVATE RESEARCH mode. self-reminder: Keep synthetic marts separate.
# ---------------------------------------------------------------------------
from datetime import datetime, timezone
from urllib.parse import urlsplit
from collections import Counter
import math

ISO2_TO_ISO3 = {'SZ':'SWZ', 'ZA':'ZAF', 'BW':'BWA', 'ZM':'ZMB', 'MW':'MWI', 'ZW':'ZWE'}
ISO3_COUNTRIES = tuple(ISO2_TO_ISO3.values())
COUNTRY_NAMES = {'SWZ':'Eswatini','ZAF':'South Africa','BWA':'Botswana',
                 'ZMB':'Zambia','MWI':'Malawi','ZWE':'Zimbabwe'}
WB_INDICATORS = {
    'SP.POP.TOTL': ('Population, total', 'people'),
    'SH.DYN.MORT': ('Under-five mortality rate', 'per 1,000 live births'),
}
WHO_INDICATOR = 'WHOSIS_000001'
WHO_SEX_CODES = ('SEX_BTSX', 'SEX_FMLE', 'SEX_MLE')
WHO_API_BASE = 'https://ghoapi.azureedge.net/api/WHOSIS_000001'
WB_API_BASE = 'https://api.worldbank.org/v2'
SOURCE_URLS = {
    'WORLD_BANK': 'https://data.worldbank.org/',
    'WHO_GHO': 'https://www.who.int/data/gho/info/gho-odata-api',
}
CANONICAL_COLS = ['source','country_iso3','year','indicator_code','sex','value','unit',
                  'source_record_id','source_period_begin','source_period_end',
                  'source_time_type','data_classification']
PUBLIC_BUSINESS_KEY = ['source','country_iso3','year','indicator_code','sex']


class SourceError(RuntimeError):
    """Source unavailable or incomplete; never silently publish a partial extract."""


class DataQualityError(RuntimeError):
    """One or more critical observations failed the quality contract."""


def http_session():
    """Session with bounded retries for transient HTTP failures."""
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    sess = requests.Session()
    retry = Retry(total=4, backoff_factor=0.7, status_forcelist=(429,500,502,503,504),
                  allowed_methods=frozenset(['GET']))
    sess.mount('https://', HTTPAdapter(max_retries=retry))
    sess.headers.update({'Accept':'application/json','User-Agent':'P07-Portfolio-Research/1.0'})
    return sess


def _request_json(session, url: str, params: dict | None = None):
    response = session.get(url, params=params, timeout=(10, 45))
    response.raise_for_status()
    try:
        return response.json()
    except ValueError as exc:
        raise SourceError(f'Non-JSON response from {urlsplit(url).netloc}') from exc


def fetch_world_bank(session=None, start=2010, end=2024, per_page=100):
    """Fetch BOTH WDI indicators; validate pagination and country scope."""
    session = session or http_session()
    if not (2000 <= int(start) <= int(end) <= 2100 and 1 <= per_page <= 1000):
        raise ValueError('Invalid year range or page size')
    country_filter = ';'.join(ISO2_TO_ISO3)
    result, audit = [], []
    for indicator in WB_INDICATORS:
        url = f'{WB_API_BASE}/country/{country_filter}/indicator/{indicator}'
        expected_pages = expected_total = None
        indicator_rows = []
        for page in range(1, 101):
            params = {'format':'json','date':f'{start}:{end}', 'per_page':per_page,'page':page}
            payload = _request_json(session, url, params)
            if not isinstance(payload,list) or len(payload)!=2 or not isinstance(payload[0],dict):
                raise SourceError(f'Unexpected WB payload structure for {indicator}, page {page}')
            meta, rows = payload
            if not isinstance(rows,list):
                raise SourceError(f'WB page missing data rows for {indicator}')
            try:
                pages,total,returned_page = int(meta['pages']),int(meta['total']),int(meta['page'])
            except (KeyError,TypeError,ValueError) as exc:
                raise SourceError('WB missing/invalid paging metadata') from exc
            if pages < 1 or returned_page != page or pages > 100:
                raise SourceError('WB pages changed or wrong page returned')
            if expected_pages is None:
                expected_pages,expected_total = pages,total
            elif (pages,total)!=(expected_pages,expected_total):
                raise SourceError('WB page totals changed within one extraction')
            indicator_rows.extend(rows)
            audit.append({'source':'WORLD_BANK','indicator':indicator,'page':page,
                          'rows':len(rows),'expected_total':total,'status':'PASS'})
            if page == expected_pages:
                break
        else:
            raise SourceError('WB page limit exceeded')
        if len(indicator_rows)!=expected_total or not indicator_rows:
            raise SourceError(f'WB {indicator}: expected {expected_total}, got {len(indicator_rows)}')
        for row in indicator_rows:
            if not isinstance(row,dict):
                raise SourceError('WB returned a non-object observation')
            row = dict(row)
            row['_requested_indicator'] = indicator
            result.append(row)
    return result, audit


def fetch_who(session=None, start=2010, end=2024, page_size=100):
    """Fetch WHO life expectancy with deterministic country-scoped OData pages."""
    session = session or http_session()
    if not (2000 <= int(start) <= int(end) <= 2100 and 1 <= page_size <= 1000):
        raise ValueError('Invalid WHO query range')
    raw,audit = [],[]
    fields = ('Id,IndicatorCode,SpatialDim,TimeDimType,TimeDim,TimeDimensionBegin,'
              'TimeDimensionEnd,Dim1Type,Dim1,NumericValue,Low,High,DataSourceDim')
    for country in ISO3_COUNTRIES:
        next_url = WHO_API_BASE
        params = {'$filter':f"SpatialDim eq '{country}' and TimeDim ge {start} and TimeDim le {end}",
                  '$select':fields,'$top':page_size,'$orderby':'Id','$skip':0}
        page = 0
        seen_urls = set()
        while True:
            page += 1
            if page > 100:
                raise SourceError(f'WHO page limit exceeded for {country}')
            if next_url in seen_urls and not params:
                raise SourceError('WHO OData nextLink cycle detected')
            seen_urls.add(next_url)
            if urlsplit(next_url).scheme!='https' or urlsplit(next_url).hostname!='ghoapi.azureedge.net':
                raise SourceError('Untrusted WHO pagination host')
            payload = _request_json(session,next_url,params)
            if not isinstance(payload,dict) or not isinstance(payload.get('value'),list):
                raise SourceError(f'WHO returned malformed OData for {country}')
            chunk=payload['value']
            if any(not isinstance(row,dict) for row in chunk):
                raise SourceError('WHO returned a non-object record')
            if any(row.get('SpatialDim') != country for row in chunk):
                raise SourceError(f'WHO returned observations outside requested {country}')
            if page == 1 and not chunk:
                raise SourceError(f'WHO returned no observations for {country}')
            raw.extend(chunk)
            audit.append({'source':'WHO_GHO','indicator':WHO_INDICATOR,'country':country,
                          'page':page,'rows':len(chunk),'status':'PASS'})
            href=payload.get('@odata.nextLink') or payload.get('odata.nextLink')
            if href:
                from urllib.parse import urljoin
                next_url=urljoin(WHO_API_BASE,href)
                params=None
            elif len(chunk)==page_size:
                # The documented service may omit nextLink; explicit skip avoids truncation.
                params={'$filter':f"SpatialDim eq '{country}' and TimeDim ge {start} and TimeDim le {end}",
                        '$select':fields,'$top':page_size,'$orderby':'Id',
                        '$skip':page*page_size}
                next_url=WHO_API_BASE
            else:
                break
    if not raw:
        raise SourceError('WHO returned no records')
    return raw,audit


def _to_number(value):
    if value is None or value=='':
        return float('nan')
    try:
        return float(value)
    except (TypeError,ValueError):
        return float('nan')


def normalize_public_observations(wb_rows:list[dict], who_rows:list[dict])->pd.DataFrame:
    """Harmonize publisher rows, while preserving WHO source-local time strings."""
    out=[]
    for row in wb_rows:
        indicator=row.get('_requested_indicator') or (row.get('indicator') or {}).get('id')
        source_code=(row.get('indicator') or {}).get('id')
        if source_code and source_code!=indicator:
            raise SourceError('WB indicator mismatch')
        iso3=row.get('countryiso3code')
        if not iso3 or iso3 not in ISO3_COUNTRIES:
            raise SourceError(f'WB country outside extraction: {iso3}')
        yr=row.get('date')
        out.append({'source':'WORLD_BANK','country_iso3':iso3,'year':yr,
                    'indicator_code':indicator,'sex':'BOTH', 'value':_to_number(row.get('value')),
                    'unit':WB_INDICATORS.get(indicator,('', 'UNKNOWN'))[1],
                    'source_record_id':f'{indicator}/{iso3}/{yr}',
                    'source_period_begin':None,'source_period_end':None,
                    'source_time_type':'YEAR','data_classification':'PUBLIC_AGGREGATE'})
    for row in who_rows:
        out.append({'source':'WHO_GHO', 'country_iso3':row.get('SpatialDim'),
                    'year':row.get('TimeDim'),'indicator_code':row.get('IndicatorCode'),
                    'sex':row.get('Dim1'),'value':_to_number(row.get('NumericValue')),
                    'unit':'years','source_record_id':str(row.get('Id') or ''),
                    'source_period_begin':row.get('TimeDimensionBegin'),
                    'source_period_end':row.get('TimeDimensionEnd'),
                    'source_time_type':row.get('TimeDimType'),
                    'data_classification':'PUBLIC_AGGREGATE'})
    return pd.DataFrame(out,columns=CANONICAL_COLS)


def validate_public_observations(df:pd.DataFrame, start=2010, end=2024):
    """Critical failures to quarantine; intentional missing source years are warnings."""
    absent=set(CANONICAL_COLS)-set(df.columns)
    if absent:
        raise DataQualityError(f'Missing required fields: {sorted(absent)}')
    records=df.copy().reset_index(drop=True)
    issues=[[] for _ in range(len(records))]
    def flag(mask,code):
        for idx,invalid in enumerate(mask):
            if bool(invalid):issues[idx].append(code)
    years=pd.to_numeric(records['year'],errors='coerce')
    vals=pd.to_numeric(records['value'],errors='coerce')
    flag(~records['country_iso3'].isin(ISO3_COUNTRIES),'INVALID_COUNTRY')
    flag(years.isna() | (years<start) | (years>end) | (years.mod(1)!=0),'INVALID_YEAR')
    flag(records['data_classification'].ne('PUBLIC_AGGREGATE'),'INVALID_CLASSIFICATION')
    flag(records['source_record_id'].fillna('').eq(''),'MISSING_SOURCE_ID')
    flag(records['indicator_code'].eq('WHOSIS_000001') & records['source'].ne('WHO_GHO'), 'INDICATOR_SOURCE_MISMATCH')
    wb=records['source'].eq('WORLD_BANK')
    who=records['source'].eq('WHO_GHO')
    flag(~wb & ~who,'INVALID_SOURCE')
    flag(wb & (~records['indicator_code'].isin(WB_INDICATORS)|records['sex'].ne('BOTH')),'INVALID_WB_DIMENSIONS')
    flag(who & (records['indicator_code'].ne(WHO_INDICATOR)|~records['sex'].isin(WHO_SEX_CODES)),'INVALID_WHO_DIMENSIONS')
    flag(who & records['source_time_type'].ne('YEAR'),'NONANNUAL_WHO_PERIOD')
    for ix,row in records.loc[who].iterrows():
        yr=years.iloc[ix]
        if pd.isna(yr): continue
        first=str(row['source_period_begin'] or '').split('T')[0]
        last=str(row['source_period_end'] or '').split('T')[0]
        if first!=f'{int(yr)}-01-01' or last!=f'{int(yr)}-12-31':
            issues[ix].append('WHO_LOCAL_DATE_MISMATCH')
    flag((records['indicator_code'].eq('SP.POP.TOTL')) & vals.notna() & ((vals<0)|(vals.mod(1)!=0)), 'BAD_POPULATION')
    flag(records['indicator_code'].eq('SH.DYN.MORT') & vals.notna() & ((vals<0)|(vals>1000)), 'BAD_U5_MORTALITY')
    flag(who & vals.notna() & ((vals<0)|(vals>130)), 'BAD_LIFE_EXPECTANCY')
    flag(records['value'].notna() & vals.isna(),'INVALID_NUMERIC_VALUE')
    # Reject ALL conflicting copies, rather than arbitrarily choosing the first.
    flag(records.duplicated(PUBLIC_BUSINESS_KEY,keep=False),'DUPLICATE_OBSERVATION_KEY')
    flagged=pd.Series([bool(x) for x in issues])
    reject=records.loc[flagged].copy()
    reject['issue_codes']=[';'.join(x) for x in issues if x]
    clean=records.loc[~flagged].copy()
    if not clean.empty:
        clean['year']=years.loc[~flagged].astype(int)
        clean['value']=vals.loc[~flagged].astype(float)
        clean=clean.sort_values(PUBLIC_BUSINESS_KEY).reset_index(drop=True)
    return clean, reject.reset_index(drop=True)


def quality_summary(clean:pd.DataFrame, quarantined:pd.DataFrame, start=2010, end=2024)->dict:
    """Compact facts and source gaps, without assuming WHO 2024 was published."""
    counters=clean.groupby(['source','indicator_code']).size().to_dict() if not clean.empty else {}
    warning=[]
    for code in ISO3_COUNTRIES:
        subset=clean[(clean['country_iso3']==code)&(clean['indicator_code']==WHO_INDICATOR)]
        years=sorted({int(y) for y in subset['year']})
        missing=sorted(set(range(start,end+1))-set(years))
        if missing:warning.append({'country_iso3':code,'indicator':WHO_INDICATOR,'missing_years':missing})
    absent_indicator_countries=[]
    for source,indicator in [('WORLD_BANK',ind) for ind in WB_INDICATORS] + [('WHO_GHO',WHO_INDICATOR)]:
        for code in ISO3_COUNTRIES:
            if clean[(clean['source']==source)&(clean['indicator_code']==indicator)&(clean['country_iso3']==code)].empty:
                absent_indicator_countries.append({'source':source,'indicator':indicator,'country_iso3':code})
    return {'clean_rows':len(clean),'quarantined_rows':len(quarantined),
            'missing_indicator_country_series':absent_indicator_countries,
            'null_values':int(clean['value'].isna().sum()) if not clean.empty else 0,
            'duplicate_business_keys':int(clean.duplicated(PUBLIC_BUSINESS_KEY).sum()) if not clean.empty else 0,
            'counts_by_source_indicator':{f'{a}/{b}':int(n) for (a,b),n in counters.items()},
            'coverage_warnings':warning,
            'note':'Missing WHO years are source coverage gaps; never imputed.'}


def stable_observation_hash(clean:pd.DataFrame)->str:
    """Canonical content hash excludes run times and is unaffected by API row order."""
    frame=clean[CANONICAL_COLS].sort_values(PUBLIC_BUSINESS_KEY).reset_index(drop=True)
    data=frame.to_csv(index=False,na_rep='',float_format='%.12g',lineterminator='\n')
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


def persist_private_mart(clean:pd.DataFrame, project_dir:str|Path)->dict:
    """Idempotent replacement of business-keyed private Parquet and DuckDB mart."""
    import duckdb  # installed by the Colab notebook
    import pyarrow  # required by pandas.to_parquet
    project=Path(project_dir)
    private_data=project/'data'/'private'
    private_out=project/'outputs'/'private'
    private_data.mkdir(parents=True,exist_ok=True)
    private_out.mkdir(parents=True,exist_ok=True)
    if clean.empty or clean.duplicated(PUBLIC_BUSINESS_KEY).any():
        raise DataQualityError('Cannot persist empty or nonunique curated observations')
    canonical=clean[CANONICAL_COLS].sort_values(PUBLIC_BUSINESS_KEY).reset_index(drop=True)
    digest=stable_observation_hash(canonical)
    path=private_data/'health_observations.parquet'
    # Replacing a deterministic snapshot avoids accumulation on a rerun.
    canonical.to_parquet(path,index=False,engine='pyarrow')
    db_path=private_out/'health_data.duckdb'
    with duckdb.connect(str(db_path)) as conn:
        conn.register('fact_current', canonical)
        conn.execute('BEGIN TRANSACTION')
        try:
            conn.execute('CREATE OR REPLACE TABLE fact_health_observations AS SELECT * FROM fact_current')
            conn.execute('CREATE OR REPLACE TABLE dim_indicator AS SELECT DISTINCT source, indicator_code, unit FROM fact_health_observations ORDER BY source, indicator_code')
            conn.execute('CREATE OR REPLACE TABLE dim_country AS SELECT DISTINCT country_iso3 FROM fact_health_observations ORDER BY country_iso3')
            unique_count=conn.execute('SELECT COUNT(DISTINCT (source,country_iso3,year,indicator_code,sex)) FROM fact_health_observations').fetchone()[0]
            actual_count=conn.execute('SELECT COUNT(*) FROM fact_health_observations').fetchone()[0]
            if unique_count!=actual_count or actual_count!=len(canonical):
                raise DataQualityError('DuckDB integrity check failed')
            conn.execute('COMMIT')
        except Exception:
            conn.execute('ROLLBACK')
            raise
    return {'rows':len(canonical),'content_sha256':digest,
            'parquet_path':str(path.relative_to(project)),
            'duckdb_path':str(db_path.relative_to(project))}


def run_live_private(project_dir:str|Path, session=None, start=2010, end=2024)->tuple[pd.DataFrame,dict]:
    """Real API ingestion for PRIVATE analysis only; no public redistribution."""
    project=Path(project_dir)
    private=project/'outputs'/'private'
    private.mkdir(parents=True,exist_ok=True)
    wb,wb_audit=fetch_world_bank(session,start,end)
    who,who_audit=fetch_who(session,start,end)
    canonical=normalize_public_observations(wb,who)
    clean,reject=validate_public_observations(canonical,start,end)
    quality=quality_summary(clean,reject,start,end)
    if not reject.empty:
        # Keep a private quarantine receipt and DO NOT replace a good mart.
        reject.to_csv(private/'rejected_public_rows_PRIVATE.csv',index=False)
        (private/'failed_quality_report.json').write_text(json.dumps(quality,indent=2))
        raise DataQualityError(f'{len(reject)} invalid records: curated output not replaced')
    previous_path=private/'real_run_manifest.json'
    previous={}
    if previous_path.exists():
        try:previous=json.loads(previous_path.read_text())
        except (ValueError,OSError):previous={}
    published=persist_private_mart(clean,project)
    manifest={'run_time_utc':datetime.now(timezone.utc).isoformat(),
        'mode':'LIVE_PRIVATE_ANALYSIS','public_release_authorized':False,
        'bulk_redistribution_authorized':False,
        'sources':['WORLD_BANK','WHO_GHO'],
        'wb_indicators':list(WB_INDICATORS),'who_indicator':WHO_INDICATOR,
        'countries_iso3':list(ISO3_COUNTRIES),'years_requested':[start,end],
        'license_review':'Review underlying providers and indicator-level rights before any publication',
        'source_attribution':{
          'World Bank':'World Development Indicators (SP.POP.TOTL, SH.DYN.MORT); https://data.worldbank.org/; include underlying source organization credits',
          'WHO':'Global Health Observatory (WHOSIS_000001); https://www.who.int/data/gho; publication of bulk extracts remains on hold'},
        'terms':{'World Bank':'https://www.worldbank.org/ext/en/legal/terms-conditions/datasets',
                 'WHO':'https://data.who.int/about/data/terms-and-conditions'},
        'audit':wb_audit+who_audit,'quality':quality,**published,
        'same_content_as_previous_run':previous.get('content_sha256')==published['content_sha256'],
        'warning':'Private Drive folder is NOT a privacy control if shared; check sharing settings.'}
    (private/'real_run_manifest.json').write_text(json.dumps(manifest,indent=2))
    (private/'quality_report.json').write_text(json.dumps(quality,indent=2))
    return clean,manifest


def dashboard_private(clean:pd.DataFrame, output_file:str|Path):
    """Three properly separated health-indicator panels; no synthetic-data mixing."""
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    if clean.empty:
        raise ValueError('No validated observations available')
    indicators=[('SP.POP.TOTL','Population','People',lambda y:y/1e6,'Millions'),
                ('SH.DYN.MORT','Under-five mortality','Deaths per 1,000 live births',lambda y:y,''),
                (WHO_INDICATOR,'Life expectancy at birth','Years',lambda y:y,'')]
    colors=['#16a6a5','#dc7e3b','#665bb8','#a0ae3c','#e05b75','#3384bc']
    fig,axes=plt.subplots(3,1,figsize=(14,12),sharex=True)
    for ax,(code,name,unit,scale,suffix) in zip(axes,indicators):
        tmp=clean[clean['indicator_code'].eq(code)].copy()
        if code==WHO_INDICATOR:
            tmp=tmp[tmp['sex'].eq('SEX_BTSX')]
        for country,color in zip(ISO3_COUNTRIES,colors):
            part=tmp[tmp.country_iso3.eq(country)].sort_values('year')
            if not part.empty:
                ax.plot(part.year,scale(part.value),label=COUNTRY_NAMES[country],color=color,lw=2,marker='o',markersize=3)
        ax.set_title(name,loc='left',fontweight='bold',fontsize=12)
        ax.set_ylabel('Millions' if suffix else unit,fontsize=9)
        ax.grid(True,alpha=.2)
        ax.spines[['top','right']].set_visible(False)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True,nbins=10))
    axes[0].legend(loc='upper center',bbox_to_anchor=(.5,1.42),ncol=3,frameon=False)
    axes[-1].set_xlabel('Reference year')
    fig.suptitle('Southern Africa | Health data intelligence',x=.07,y=.99,ha='left',fontsize=18,fontweight='bold')
    #fig.text(.07,.012,'Sources: World Bank WDI (SP.POP.TOTL, SH.DYN.MORT); WHO GHO (WHOSIS_000001). '
    #        'WHO 2024 may be unavailable. Research preview; verify rights before public redistribution.',fontsize=8)
    fig.subplots_adjust(top=.87,bottom=.08,hspace=.38)
    output=Path(output_file)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=180,bbox_inches='tight')
    return fig
