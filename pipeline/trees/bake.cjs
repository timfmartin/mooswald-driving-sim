const {chromium}=require('playwright');const http=require('http'),fs=require('fs'),path=require('path');const root=path.resolve(process.argv[2]||__dirname); // folder with index.html and the ez-tree build; raw.json is written there
const sv=http.createServer((q,r)=>{const u=q.url==='/'?'/index.html':q.url;fs.readFile(path.join(root,u),(e,d)=>{r.writeHead(e?404:200,{'content-type':u.endsWith('.js')?'text/javascript':'text/html'});r.end(d)})}).listen(0,async()=>{
const b=await chromium.launch();const p=await b.newPage();p.on('pageerror',e=>console.log('ERR',e.message));await p.goto(`http://localhost:${sv.address().port}/`);await p.waitForFunction('window.ok',null,{timeout:20000});console.log(await p.evaluate('window.names.join(", ")'));
const L=[['Oak Medium',11],['Oak Large',5],['Ash Medium',21],['Ash Large',8],['Aspen Medium',3],['Aspen Large',17],['Pine Medium',4],['Pine Large',9],['Bush 1',2],['Bush 2',6]];const out=[];
for(const[n,s]of L){const o=await p.evaluate(([n,s])=>window.bake(n,s),[n,s]);console.log(n,o.leaf,o.bark,'branches',o.b.tris,'leaves',o.l.tris);out.push(o)}
fs.writeFileSync(root+'/raw.json',JSON.stringify(out));await b.close();sv.close()});
