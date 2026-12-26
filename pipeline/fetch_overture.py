import sys,os,json,time
import pyarrow.fs as pf, pyarrow.dataset as ds, pyarrow.compute as pc
from pyproj import Transformer
from urllib.parse import urlparse
theme,typ,out=sys.argv[1:4]
u=urlparse(os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy') or '')
pf.initialize_s3(pf.S3LogLevel.Off) if hasattr(pf,'initialize_s3') else None
kw=dict(anonymous=True,region='us-west-2',connect_timeout=15,request_timeout=40)
if u.hostname: kw['proxy_options']={'scheme':'http','host':u.hostname,'port':u.port,**({'username':u.username,'password':u.password} if u.username else {})}
if os.environ.get('SSL_CERT_FILE'): kw['tls_ca_file_path']=os.environ['SSL_CERT_FILE']
try: fs=pf.S3FileSystem(**kw)
except TypeError: kw.pop('tls_ca_file_path',None); fs=pf.S3FileSystem(**kw)
t=Transformer.from_crs(25832,4326,always_xy=True)
xs,ys=zip(*[t.transform(e,n) for e in(410950,413050) for n in(5317950,5320050)])
a,b,c,d=min(xs),max(xs),min(ys),max(ys)
t0=time.time()
D=ds.dataset(f'overturemaps-us-west-2/release/2026-12-16.0/theme={theme}/type={typ}/',filesystem=fs,format='parquet')
f=(pc.field('bbox','xmin')<b)&(pc.field('bbox','xmax')>a)&(pc.field('bbox','ymin')<d)&(pc.field('bbox','ymax')>c)
T=D.to_table(filter=f)
import pyarrow.parquet as pq; pq.write_table(T,out)
print(theme,typ,T.num_rows,round(time.time()-t0),'s',T.column_names)
