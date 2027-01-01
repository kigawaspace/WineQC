const fs=require('fs'),path=require('path'),vm=require('vm'),assert=require('assert/strict');
process.chdir(path.join(__dirname,'../outputs/app'));
const out='../acceptance';fs.mkdirSync(out,{recursive:true});
const src=fs.readFileSync('WineQC.html','utf8').split('<script>')[1].split('</script>')[0];
const {csv,rank,predict,drift,M}=vm.runInNewContext(src.split('const $=')[0]+'\n;({csv,rank,predict,drift,M})');
const records=[];
function test(name,task){
 try{task();records.push([name,'PASS',''])}
 catch(e){records.push([name,'FAIL',e.message.slice(0,100).replaceAll(',','，').replace(/\r?\n/g,' ')])}
}
const [h,x]=fs.readFileSync('template.csv','utf8').trim().split(/\r?\n/);
const row=x.split(','),plain=h+'\n'+x;
const change=(i,v)=>h+'\n'+row.map((s,j)=>i===j?v:s).join(',');
const reject=(name,s)=>test(name,()=>assert.throws(()=>csv(s)));
reject('空文件','');reject('只有表头',h);reject('缺少必需字段',plain.replace('density','other'));
reject('列名重复',plain.replace('density','ph'));reject('列数不一致',plain+',1');
reject('空单元格',change(0,''));reject('非数值',change(3,'abc'));reject('无穷值',change(3,'1e999'));
reject('非法引号拼接',change(0,'1""2'));
reject('引号未闭合',change(0,'"12'));reject('负残糖',change(3,'-1'));
reject('固定酸度为零',change(0,0));reject('密度为零',change(7,0));reject('游离量大于总量',change(5,999));
reject('pH超过14',change(8,14.1));reject('酒精度超过100',change(10,101));
reject('白葡萄酒误导入',h+',type\n'+x+',white');reject('非整数评分',h+',quality\n'+x+',4.5');
reject('评分超界',h+',quality\n'+x+',11');reject('10001条记录',h+('\n'+x).repeat(10001));
test('10000条记录',()=>assert.equal(csv(h+('\n'+x).repeat(10000)).length,10000));
test('列顺序打乱',()=>assert.equal(JSON.stringify(csv([h,x].map(s=>s.split(',').reverse().join(',')).join('\n'))),JSON.stringify(csv(plain))));
test('分号及带引号列名',()=>assert.equal(csv(h.split(',').map(s=>'"'+s+'"').join(';')+'\n'+x.replaceAll(',',';')).length,1));
test('额外带逗号的备注',()=>assert.equal(csv(h+',note\n'+x+',"A,B"')[0].length,11));
test('评分不参与预测',()=>assert.equal(JSON.stringify(predict([...M.demo[0].slice(0,11),0])),JSON.stringify(predict([...M.demo[0].slice(0,11),10]))));
test('重复记录保留且同分按序',()=>assert.ok(rank([M.demo[0],M.demo[0]],'E6',30).every((r,i)=>r.id===i&&r.selected===(i===0))));
for(const p of [1,30,50,100])test('复核'+p+'%',()=>assert.equal(rank(M.demo,'E10',p).filter(r=>r.selected).length,Math.ceil(272*p/100)));
test('小批量不告警',()=>assert.ok(drift(Array(29).fill(M.demo[0])).every(t=>!t.flag)));
test('30条明显偏移告警',()=>assert.ok(drift(Array(30).fill(M.demo[0])).some(t=>t.flag)));
fs.writeFileSync(path.join(out,process.argv[2]||'cases.csv'),'\ufeff用例,状态,说明\n'+records.map(r=>r.join(',')).join('\n'));
const failed=records.filter(r=>r[1]==='FAIL');console.log(records.length,'cases',failed);process.exitCode=Number(!!failed.length);
