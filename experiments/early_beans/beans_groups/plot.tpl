<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>How much does showing acoustic groups help?</title>
<style>
*{box-sizing:border-box}
body{margin:0;font:13px var(--font-sans,system-ui,sans-serif);font-variant-numeric:tabular-nums;color:var(--foreground,#17272c)}
main{--fg:var(--foreground,#15292e);--sub:var(--muted-foreground,#546570);--edge:var(--border,#d1d9df);--group:var(--chart-2,#12846a);--single:var(--chart-1,#4176c1)}
header,nav,section,.key,.tags{display:flex;align-items:center}header{justify-content:space-between;gap:8px;border-bottom:1px solid var(--edge);margin-bottom:12px}
button,select{color:var(--fg);background:transparent;font:inherit;cursor:pointer;border:0;border-radius:0}
button{font-weight:570;color:var(--sub);padding:6px 0 10px;border-bottom:2px solid transparent}
button[aria-pressed=true]{border-bottom-color:var(--group);color:var(--fg)}
nav{gap:18px}
select{max-width:100%;font-size:12px;color:var(--sub);padding:4px 1px}
select option{background:var(--background,white);color:var(--fg)}
section{justify-content:space-between;gap:14px;flex-wrap:wrap}
#groupcount{font-size:13px;font-weight:550}
#groupcount b{font-weight:680}
.tags{gap:18px;align-items:flex-end;font-size:12px}
.tags label{display:flex;align-items:center;gap:4px}
.small,footer{color:var(--sub);font-size:12px;line-height:1.4}
#details{margin-top:7px}
.row{display:grid;grid-template-columns:110px minmax(70px,1fr) 72px 78px 56px;gap:10px;align-items:center;min-height:43px}
.label{font-weight:510}.label small{display:block;font-size:11px;color:var(--sub);font-weight:400}
.num{text-align:right}.key{justify-content:flex-end;gap:5px;font-size:12px}
.head{margin-top:12px;color:var(--sub);min-height:24px;font-size:12px}
.last{border-top:1px solid var(--edge);margin-top:6px;padding-top:4px;font-weight:660}
.last .label{font-weight:660}
.ruler{height:30px;position:relative}
.axis{height:16px;position:relative}
.axis span{position:absolute;color:var(--sub);font-size:10px;transform:translateX(-50%);white-space:nowrap}
.axis span:first-child{transform:none}.axis span:last-child{transform:translateX(-100%)}
.tick{position:absolute;top:9px;height:12px;width:1px;background:var(--edge)}
.line{position:absolute;height:1px;top:14.5px;left:0;right:0;background:var(--edge)}
.bar{position:absolute;top:13px;height:4px;background:color-mix(in srgb,var(--fg) 35%,var(--edge));border-radius:3px}
.dot,.box{display:inline-block;width:11px;height:11px;flex:none}.dot{background:var(--group);border-radius:50%}.box{background:var(--single);border-radius:1px;width:9px;height:9px}
.ruler .dot,.ruler .box{position:absolute;transform:translate(-50%,-50%)}
.grouped{font-weight:620}footer{margin:9px 0 2px}
@media(max-width:540px){body{font-size:12px}.row{grid-template-columns:78px 1fr 47px 51px 37px;gap:4px;min-height:42px}.head{min-height:19px;margin-top:10px}.head,.key,.label small{font-size:10px}.key{gap:2px}.axis span:nth-child(2),.axis span:nth-child(4){display:none}.key .dot,.key .box{width:7px;height:7px}nav{gap:14px}#groupcount{font-size:12px}.tags{justify-content:space-between;gap:8px;width:100%}select{font-size:11px}.small,footer{font-size:11px}section{gap:6px}.tags label{gap:0}.ruler .dot{width:9px;height:9px}.ruler .box{width:8px;height:8px}}
</style></head><body>
<main>
<header><nav aria-label="Embedding model"><button id="perch">Perch</button><button id="song">SongMAE</button></nav>
<select aria-label="Evaluation subset" id="subset"><option value="unshown">Unshown recordings</option><option value="all">All recordings</option><option value="novel_species">Unshown species</option></select></header>
<section><div id="groupcount"></div>
<div class="tags"><label><select id="rule" aria-label="Decision rule"><option value="direct">Highest score</option><option value="rank">Balanced ranking</option><option value="excess">Above pool mean</option><option value="raw">Before smoothing</option></select></label>
<label><select aria-label="Metric" id="metric"><option>Accuracy</option><option>Sensitivity</option><option>Specificity</option></select></label></div>
</section>
<div class="small" id="details"></div><div id="chart" aria-live="polite"></div><footer id="caption"></footer>
</main>
<script>
const data=CHART_DATA, get=x=>document.getElementById(x);
let model='perch';
const labels=['Birds','Amphibians','Insects','Mammals','Mean'];
const desc={direct:'Primary rule. Pick the highest of the four scores after three rounds of neighbor averaging.',rank:'Use the known 50/50 split. Mark the top half of each full task positive before selecting a subset.',excess:'Exploratory rule. Test each class against its mean score across the unlabeled pool.',raw:'Assign the highest-scoring animal in each group to all its members, without neighbor averaging.'};
const avg=a=>a.reduce((x,y)=>x+y,0)/a.length;
function show(k){
model=k;
for(const m of ['perch','song'])get(m).setAttribute('aria-pressed',k===m);
let subset=get('subset').value,rule=get('rule').value,index=get('metric').selectedIndex;
let main=data.series[subset][k][rule], c=data.groupCorrect[k];
let val=main.map(arr=>{const y=arr.map(t=>100*t[index]);return y.concat(avg(y))});
let min=index===0?0:0, ticks=[0,25,50,75,100];
get('groupcount').innerHTML='Group labels correct &nbsp; <b>'+c[0]+'/27</b> vs <b>'+c[1]+'/27</b>';
get('details').textContent=desc[rule];
let html='<div class="row head"><span>Task</span><div class="axis">'+ticks.map(v=>'<span style="left:'+v+'%">'+v+'%</span>').join('')+'</div><span class="key"><i class="dot"></i>Grouped</span><span class="key"><i class="box"></i>Separate</span><span class="num">Gap</span></div>';
for(let j=0;j<5;j++){
let a=val[0][j],b=val[1][j],delta=a-b;
let o=Math.abs(a-b)<6?4:0;
html+='<div class="row '+(j===4?'last':'')+'"><div class="label">'+labels[j]+(j===4?'':'<small>n = '+main[0][j][3].toLocaleString('en-US')+'</small>')+'</div><div class="ruler" aria-hidden="true"><div class="line"></div>'+ticks.map(t=>'<i class="tick" style="left:'+t+'%"></i>').join('')+'<i class="bar" style="left:'+Math.min(a,b)+'%;width:'+Math.abs(delta)+'%"></i><i class="box" style="left:'+b+'%;top:'+(15+o)+'px"></i><i class="dot" style="left:'+a+'%;top:'+(15-o)+'px"></i></div><div class="num grouped">'+a.toFixed(1)+'</div><div class="num">'+b.toFixed(1)+'</div><div class="num">'+(delta<0?'−':'+')+Math.abs(delta).toFixed(1)+'</div></div>';
}
get('chart').innerHTML=html;
get('caption').textContent='Same 81 spectrograms per encoder. Astra rated triplets with graph links or shuffled clips individually. Group totals use the most common animal among unshown members. Task values are percentages. Gaps are percentage points. Each task counts equally.';
}
for(const k of ['perch','song'])get(k).onclick=()=>show(k);
for(const p of ['rule','metric','subset'])get(p).onchange=()=>show(model);
show(model);
</script></body></html>
