const fs=require('fs'),path=require('path'),vm=require('vm');
process.chdir(path.join(__dirname,'../outputs/app'));
const src=fs.readFileSync('WineQC.html','utf8').split('<script>')[1].split('</script>')[0];
const {drift,M}=vm.runInNewContext(src.split('const $=')[0]+'\n;({drift,M})');
const red=M.demo.map(x=>x.slice(0,11)),white=JSON.parse(fs.readFileSync('expected.json')).shift;
let seed=20261231;
function pick(set,n){
 const arr=set.slice();
 for(let i=0;i<n;i++){
  seed=(Math.imul(1664525,seed)+1013904223)>>>0;
  const j=i+Math.floor((arr.length-i)*seed/4294967296);
  [arr[i],arr[j]]=[arr[j],arr[i]];
 }
 return arr.slice(0,n);
}
const rows=['batch,white_pct,white_count,repeats,alerts,rate,mean_flagged,threshold'];
for(const n of [30,100,200])for(const pct of [0,10,20,30,50,100]){
 const k=n*pct/100;
 let alerts=0,flags=0,threshold;
 for(let r=0;r<200;r++){
  const d=drift([...pick(red,n-k),...pick(white,k)]);
  const count=d.filter(t=>t.flag).length;
  alerts+=Number(count>0);flags+=count;threshold=d[0].limit;
 }
 rows.push([n,pct,k,200,alerts,alerts/200,flags/200,threshold].join(','));
}
fs.mkdirSync('../acceptance',{recursive:true});
fs.writeFileSync('../acceptance/drift_stress.csv',rows.join('\n'));console.log(rows.join('\n'));
