const names=['固定酸度','挥发性酸度','柠檬酸','残糖','氯化物','游离二氧化硫','总二氧化硫','密度','pH','硫酸盐','酒精度'];
const units=['g/L','g/L','g/L','g/L','g/L','mg/L','mg/L','g/cm³','','g/L','% vol'];
const f=Math.fround, base=f(-Math.log(f(f(1/f(M.base))-1)));
function predict(x){
 const v=[...x.slice(0,11),x[6]-x[5],x[5]/x[6],x[1]/x[0]].map(f);
 let sum=base;
 for(const [l,r,i,s] of M.trees){
  let n=0;
  while(l[n]>=0)n=v[i[n]]<f(s[n])?l[n]:r[n];
  sum=f(sum+f(s[n]));
 }
 const E6=1-f(1/f(1+f(Math.exp(-sum))));
 const z=x.slice(0,11).reduce((a,b,j)=>a+(b-M.mean[j])/M.scale[j]*M.coef[j],M.intercept);
 return {E6,E10:M.alpha*E6+(1-M.alpha)/(1+Math.exp(z))};
}
function validate(x,row){
 for(let j=0;j<11;j++)if(!Number.isFinite(x[j])||x[j]<0||x[j]>1e6)throw Error(row+names[j]+'数值无效');
 if(!x[0]||!x[6]||!x[7]||x[8]>14||x[10]>100||x[5]>x[6])throw Error(row+'请检查固定酸度、密度、pH、酒精度及二氧化硫含量');
 if(x[11]!=null&&(!Number.isInteger(x[11])||x[11]<0||x[11]>10))throw Error(row+'quality需为0至10的整数');
 return x;
}
function csv(text){
 let lines=text.replace(/^\uFEFF/,'').trim().split(/\r?\n/).filter(l=>l.trim());
 if(lines.length<2||lines.length>10001)throw Error('请提供1至10000条数据');
 const sep=lines[0].includes(';')?';':',';
 function split(s){
  let fields=[],a='',q=false,closed=false;
  for(let i=0;i<s.length;i++){
   if(s[i]==='"'){
    if(q&&s[i+1]==='"'){a+='"';i++}
    else if(q){q=false;closed=true}
    else if(closed||a.trim())throw Error('CSV引号位置错误');
    else q=true;
   }else if(!q&&s[i]===sep){fields.push(a.trim());a='';closed=false}
   else if(closed&&s[i].trim())throw Error('CSV结束引号后存在多余字符');
   else a+=s[i];
  }
  if(q)throw Error('CSV引号未闭合');
  return fields.concat(a.trim());
 }
 const h=split(lines.shift()).map(c=>c.toLowerCase().replace(/[._]/g,' ').replace(/\s+/g,' '));
 if(new Set(h).size!==h.length)throw Error('存在重复列名');
 const indexes=M.columns.map(c=>{if(!h.includes(c))throw Error('缺少列 '+c);return h.indexOf(c)});
 if(h.includes('quality'))indexes.push(h.indexOf('quality'));
 return lines.map((line,i)=>{
  const cells=split(line), label='第'+(i+2)+'行 · ';
  if(cells.length!==h.length)throw Error(label+'列数不一致');
  if(h.includes('type')&&!['red','红葡萄酒'].includes(cells[h.indexOf('type')].toLowerCase()))throw Error(label+'仅支持红葡萄酒');
  return validate(indexes.map(j=>/^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(cells[j])?Number(cells[j]):NaN),label);
 });
}
function drift(rows){
 const n=rows.length,m=M.reference[0].length;
 const limit=Math.sqrt(-.5*Math.log(.05/22)*(1/n+1/m));
 return M.reference.map((y,j)=>{
  const x=rows.map(v=>v[j]).sort((a,b)=>a-b);
  let a=0,b=0,d=0;
  while(a<n||b<m){
   const val=Math.min(x[a]??Infinity,y[b]??Infinity);
   while(a<n&&x[a]<=val)a++;
   while(b<m&&y[b]<=val)b++;
   d=Math.max(d,Math.abs(a/n-b/m));
  }
  const median=t=>(t[Math.floor((t.length-1)/2)]+t[Math.floor(t.length/2)])/2;
  return {j,d,limit,flag:n>=30&&d>limit,now:median(x),ref:median(y)};
 }).sort((a,b)=>b.d-a.d);
}
function rank(rows,model,pct){
 const k=Math.ceil(rows.length*pct/100);
 return rows.map((x,id)=>({x,id,...predict(x)})).sort((a,b)=>b[model]-a[model]||a.id-b.id).map((v,i)=>({...v,selected:i<k}));
}
