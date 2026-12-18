
'use strict';
const $=id=>document.getElementById(id);
const pack=JSON.parse($('dataPayload').textContent),s=pack.stats;
const fmt=n=>n.toLocaleString('en-US'),pct=(f,d=1)=>Number.isFinite(f)?(100*f).toFixed(d)+'%':'—';
const euro=(v,places=0)=>v.toLocaleString('en-IE',{style:'currency',currency:'EUR',minimumFractionDigits:places,maximumFractionDigits:places});
const text=(id,txt)=>$(id).textContent=txt;
const html=(id,txt)=>$(id).innerHTML=txt;
const metric=(value,name,caption='')=>`<div><strong>${value}</strong><span>${name}</span>${caption?`<small>${caption}</small>`:''}</div>`;
const action=(id,fn)=>$(id).addEventListener('click',fn);
const select=(id,options)=>options.forEach(([value,label])=>$(id).add(new Option(label,value)));
const nav=document.querySelector('nav'),links=[...nav.querySelectorAll('a')];
function handleScroll(){
  const target=links.filter(a=>$(a.hash.slice(1)).getBoundingClientRect().top<=112).pop();
  links.forEach(a=>a.classList.toggle('active',a===target));
  $('progress').style.width=100*scrollY/Math.max(1,document.documentElement.scrollHeight-innerHeight)+'%';
}
addEventListener('scroll',handleScroll,{passive:true});addEventListener('resize',handleScroll);
function menu(on){nav.classList.toggle('open',on);$('menu').setAttribute('aria-expanded',on)}
action('menu',()=>menu(!nav.classList.contains('open')));
nav.addEventListener('click',()=>menu(false));
document.addEventListener('keydown',e=>{if(e.key==='Escape')menu(false)});
function choices(id,labels,onChange,numbered=false,first=0){
  const buttons=labels.map((label,i)=>{
    const b=document.createElement('button');
    b.innerHTML=(numbered?`<span>0${i+1}</span>`:'')+label;
    $(id).append(b);
    b.onclick=()=>{buttons.forEach((v,j)=>v.setAttribute('aria-pressed',j===i));onChange(i)};
    return b;
  });
  buttons[first].click();
}
const stages=[
  ['Define','What decision can the manager change?','A reserved room may go empty. The manager wants to know which guests to contact early enough to offer a date change or prepare a waitlist.','A review policy, a daily call budget and a way to measure unsold nights.'],
  ['Gather','What was on the reservation at booking?','Join the dates, room type, quoted rate and guest history using the reservation ID. For past stays, add the final cancellation status as the outcome.','A dated row for each reservation. Keep the final outcome separate from the inputs.'],
  ['Explore','What looks unusual?','Count cancellations within lead-time bands and across sales channels. Check duplicate IDs, invalid calendar dates, free stays and missing fields.','A list of usable inputs and records that need investigation.'],
  ['Model','How can we rank new bookings?','Train XGBoost on resolved stays. Use a later month to choose when to stop adding trees. Reserve future bookings for an independent test.','A scoring model and a fixed list of input columns.'],
  ['Deploy','When should an alert arrive?','Score a new booking immediately or run a daily batch. Check the date and category values before passing the record to the saved model.','A ranked list of review candidates. The guest’s reservation remains active.'],
  ['Monitor','Is the system helping?','The data team checks missed cancellations and false alarms. Managers check call volumes. Leadership tracks unsold nights, net revenue and complaints.','A monitoring report and a trigger for investigating changes in performance.'],
  ['Decide','Did the calls make a difference?','Compare similar bookings randomly assigned to outreach or normal service. Ask if earlier notice created enough extra sales to cover the work.','A decision to expand, adjust or stop the pilot. Feed the evidence into the next cycle.']
];
choices('stages',stages.map(d=>d[0]),i=>{
  const [,q,a,out]=stages[i];
  html('stageDetail',`<div><h3>${q}</h3><p>${a}</p></div><div><small>Output · 0${i+1}</small><p>${out}</p></div>`)
},true);
html('rawMetrics',[metric(fmt(s.input_rows),'Reservations'),metric(fmt(s.cancelled),'Cancelled'),metric(pct(s.cancelled/s.input_rows),'Cancellation rate'),metric(fmt(s.input_rows-s.cancelled),'Kept')].join(''));
text('overall',pct(s.cancelled/s.input_rows));$('bars').style.setProperty('--mean',pct(s.cancelled/s.input_rows,5));
const dimensions=[
  ['lead','Lead time','Days ahead','181+ days','Long lead times stand out','Nearly three in four bookings made more than 180 days ahead cancelled. Within a week of arrival the share was under one in ten. Long lead times also give managers more time to act.',6],
  ['channel','Sales channel','Channel','Online bookings','Channel changes the mix','Online bookings account for the most cancellations. A comparison with offline reservations should also account for differences in price and lead time.',0],
  ['requests','Special requests','Requests','No requests','Check when requests arrive','Bookings with several requests rarely cancelled in this file. If guests added requests later, using them to score new bookings would give the model information it could never have at that point.',0],
  ['price','Room rate','Nightly rate','€100.01–125','Price has a mixed signal','The cancellation rate rises and then falls. Price can reflect room category, dates or sales channel. A discount may not change a guest’s plans.',3],
  ['month','Arrival month','Month','July arrivals','Compare like seasons','July has the highest observed rate. Some months occur twice in this sample. Compare year by year before planning staffing around these figures.',6]
];
choices('dimensions',dimensions.map(d=>d[1]),i=>{
  const [key,,axis,caption,title,body,idx]=dimensions[i],rows=s.eda[key];
  text('chartLabel',axis);
  html('bars',rows.map(([group,n,c])=>`<div class="barRow" title="${fmt(c)} of ${fmt(n)} cancelled"><span>${group}</span><div><i style="width:${pct(c/n,3)}"></i><b>${pct(c/n)}</b></div><span>${fmt(n)}</span></div>`).join(''));
  const [,n,c]=rows[idx];
  html('reading',`<span class="tag">${caption}</span><strong>${pct(c/n)}</strong><h3>${title}</h3><p>${body}</p><p><b>${fmt(c)} of ${fmt(n)}</b> cancelled.</p>`);
});
html('timeline',[[s.training,'Train','Arrivals through 31 May 2018'],[s.validation,'Validate','June 2018 arrivals'],[s.test,'Test','Bookings made 1 July – 30 September 2018']].map(([n,label,t])=>`<div><b>${label} · ${fmt(n)}</b><small>${t}</small></div>`).join(''));
const codes=[
  ['Keep future results hidden','Use the date of arrival to identify stays whose outcomes are already known. Test only bookings made after the model is fixed.','A random split could put similar bookings from the same tour group on both sides.'],
  ['Turn a booking into numbers',`The model receives ${s.feature_count} columns per stay. A room type becomes a set of binary indicators. The saved column order makes new rows comparable with training rows.`,'Booking status would give away the answer. A booking ID could teach the model patterns in the numbering system.'],
  ['Let each tree correct the last',`We allow up to 450 trees. Validation log loss measures how much the model penalises a wrong prediction, especially a confident one. The lowest loss occurred at tree ${s.trees}.`,'The learning rate controls how much each tree contributes. We stop after 35 rounds without improvement and retain the best set.'],
  ['Turn a score into an alert','For this pilot we start with a score of 0.60. Below it, the booking follows normal service. At or above it, the manager sees an alert.','The threshold sets the workload. You can move it in the next section without training another model.']
];
const snippets=[...document.querySelectorAll('.snippet')];
choices('codeNav',snippets.map(n=>n.dataset.label),i=>{
 snippets.forEach((n,j)=>n.hidden=i!==j);
 ['codeTitle','codeBody','codeExtra'].forEach((k,j)=>text(k,codes[i][j]));
 text('copy','Copy')
},false,2);
action('copy',async()=>{
 const node=document.querySelector('.snippet:not([hidden]) code');
 try{await navigator.clipboard.writeText(node.textContent);text('copy','Copied')}
 catch{const range=document.createRange();range.selectNodeContents(node);getSelection().removeAllRanges();getSelection().addRange(range);text('copy','Selected')}
});
function save(file,content,type){
  const a=document.createElement('a'),url=URL.createObjectURL(new Blob([content],{type}));
  a.download=file;a.href=url;document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),20000);
}
document.querySelectorAll('.dl').forEach(b=>b.onclick=()=>save('INN-Hotels-XGBoost.zip',Uint8Array.from(atob($('package').textContent),c=>c.charCodeAt(0)),'application/zip'));
const prettyDate=d=>new Date(d+'T00:00:00Z').toLocaleDateString('en-GB',{day:'numeric',month:'short',timeZone:'UTC'});
const iso=stamp=>new Date(stamp).toISOString().slice(0,10);
function calendar(x){
 const start=Date.UTC(x.arrival_year,x.arrival_month-1,x.arrival_date),book=start-x.lead_time*86400000;
 return {arrival:iso(start),booked:iso(book),arrival_weekday:(new Date(start).getUTCDay()+6)%7,booking_weekday:(new Date(book).getUTCDay()+6)%7}
}
const rows=pack.rows.map(([id,p,y,...data])=>{
 const x=Object.fromEntries(pack.keys.map((k,i)=>[k,data[i]])),n=x.no_of_week_nights+x.no_of_weekend_nights;
 return {id,p,y,x,n,amount:Math.round(n*x.avg_price_per_room*100)/100,...calendar(x)}
});
function predict(x){
 const features={...x,...calendar(x)};
 features.nights=x.no_of_week_nights+x.no_of_weekend_nights;
 features.guests=x.no_of_adults+x.no_of_children;
 features.value_eur=Math.round(features.nights*x.avg_price_per_room*100)/100;
 Object.keys(pack.categories).forEach(k=>features[k+'_'+x[k]]=1);
 const v=pack.fields.map(k=>Math.fround(features[k]??0));
 let z=Math.fround(Math.log(pack.base/(1-pack.base)));
 for(const tree of pack.trees){
  let node=tree[0];
  while(Array.isArray(node)){
   const [key,limit,left,right]=node;
   node=tree[v[key]<Math.fround(limit)?left:right]
  }
  z=Math.fround(z+Math.fround(node))
 }
 return 1/(1+Math.exp(-z))
}
const rankBar=(name,v)=>`<div class="rankline"><span>${name}</span><i style="width:${pct(v/s.top_k,4)}"></i><b>${fmt(v)}</b></div>`;
html('ranking',rankBar('90-day rule',s.baseline_90_days.tp)+rankBar('XGBoost',s.top_k_hits)+`<small>${s.top_k_hits-s.baseline_90_days.tp} additional cancellations identified at equal review volume. A correct alert does not guarantee a recovered sale.</small>`);
const actual=s.test_cancellations,total=rows.length;
text('calibration',`ROC AUC is ${s.test_metrics.auc.toFixed(3)}. In a random pair of one cancelled and one kept booking, the model ranks the cancelled one higher about ${pct(s.test_metrics.auc)} of the time, counting ties as half. But the mean score is ${pct(s.test_mean_score)} while ${pct(actual/total)} actually cancelled. The model underestimates risk overall.`);
let bins='';
for(let b=0;b<10;b++){
 const group=rows.filter(r=>Math.floor(10*r.p)===b);
 if(group.length)bins+=`<tr><td>${10*b} to &lt;${10*(b+1)}%</td><td>${fmt(group.length)}</td><td>${pct(group.reduce((sum,r)=>sum+r.y,0)/group.length)}</td></tr>`
}
html('reliability',`<table><thead><tr><th>Risk score</th><th>Bookings</th><th>Cancelled</th></tr></thead><tbody>${bins}</tbody></table>`);


const errors={
 tp:['True positive','Early warning','These stays cancelled. The alert might give staff time to confirm a change and offer the room to someone on the waitlist.','Measure how many nights the hotel actually resells.'],
 fn:['False negative','A vacancy with no warning','No alert went out, but the guest cancelled. Staff may have to discount the room or pay a commission to find someone at short notice.','A lower threshold catches more risk and creates a longer review list.'],
 fp:['False positive','A guest who kept the booking','The desk would spend time on a reservation that stayed active. Releasing it based on the score could leave a guest without a room.','Keep the booking intact and limit repeat messages.'],
 tn:['True negative','Normal service','The booking stayed active and generated no alert. Staff time was available for other guests.','Keep routine reminders consistent across guests.']
};
let currentError='fn',counts,alerts,cut,selected=rows.find(r=>r.id==='INN16265')||rows[0],page=0,visible=[];
function showError(key){
 currentError=key;
 for(const id of Object.keys(errors))$(id).setAttribute('aria-pressed',id===key);
 const [name,title,copy,note]=errors[key];
 html('consequence',`<span class="tag">${name} · ${fmt(counts[key])} bookings</span><h3>${title}</h3><p>${copy}</p><p><b>${note}</b></p>`);
}
Object.keys(errors).forEach(id=>action(id,()=>showError(id)));
const days=Array.from(new Set(rows.map(r=>r.booked))).sort();
select('day',[['all','All test dates'],...days.map(d=>[d,prettyDate(d)+' 2018'])]);
$('day').value='2018-07-12';
select('deskCut',Array.from({length:21},(_,i)=>[i*5,i*5+'%']));
let limit=0,eligible=[];
for(const field of ['maxCalls','deskLimit']){
 select(field,[[0,'No limit'],...[1,2,3,5,10,15,20,30].map(v=>[v,String(v)])]);
 $(field).onchange=e=>threshold(+$('cutoff').value,+e.target.value);
}
const size=6;
function showQueue(){
 const d=$('day').value;
 visible=alerts.filter(r=>d==='all'||r.booked===d);
 const bookedCount=d==='all'?total:rows.filter(r=>r.booked===d).length;
 const start=page*size,end=Math.min(visible.length,start+size),reveal=$('reveal').checked;
 const qualifying=d==='all'?eligible.length:eligible.filter(r=>r.booked===d).length;
 text('queueMeta',`${fmt(visible.length)} of ${fmt(bookedCount)} bookings flagged · ${fmt(visible.reduce((a,r)=>a+r.n,0))} room nights under review`+(limit?` · ${fmt(qualifying-visible.length)} over the daily limit`:''));

 const list=visible.slice(start,end);
 const body=$('queue').tBodies[0];
 body.innerHTML=list.map(r=>`<tr class="${r.id===selected.id?'picked':''}"><td><button data-row="${r.id}">${r.id}</button></td><td>${pct(r.p)}</td><td>${reveal?(r.y?'Cancelled':'Kept'):'Hidden'}</td><td>${prettyDate(r.arrival)}</td><td>${r.n}</td><td>${euro(r.amount,2)}</td><td>${prettyDate(r.booked)}</td><td>${r.x.market_segment_type}</td></tr>`).join('')||'<tr><td colspan="8">No alerts on this date. Try all test dates or a lower threshold.</td></tr>';
 body.querySelectorAll('button').forEach(button=>button.onclick=()=>{
  loadExample(rows.find(r=>r.id===button.dataset.row));showQueue();$('sandbox').scrollIntoView({block:'start'});$('lead').focus({preventScroll:true})
 });
 text('pageCount',visible.length?`${fmt(start+1)}–${fmt(end)} of ${fmt(visible.length)}`:'No reviews');
 $('prev').disabled=page===0;$('next').disabled=end===visible.length;$('export').disabled=!visible.length;
}
$('day').onchange=()=>{page=0;showQueue()};
$('reveal').onchange=showQueue;
action('next',()=>{page++;showQueue()});action('prev',()=>{page--;showQueue()});
action('export',()=>{
 const csv=['Booking_ID,booked,arrival,market_segment_type,lead_time,nights,avg_price_per_room,value_eur,score,review',
 ...visible.map(r=>[r.id,r.booked,r.arrival,r.x.market_segment_type,r.x.lead_time,r.n,r.x.avg_price_per_room,r.amount.toFixed(2),r.p,true].join(','))].join('\r\n');
 save(`INN-alerts-${$('day').value}-${Math.round(cut*100)}pct${limit?"-max"+limit:""}.csv`,csv,'text/csv;charset=utf-8');
});
const controls={lead:'lead_time',rate:'avg_price_per_room',requests:'no_of_special_requests',market:'market_segment_type',meal:'type_of_meal_plan',parking:'required_car_parking_space'};
select('requests',[0,1,2,3,4,5].map(v=>[v,String(v)]));
select('market',pack.categories.market_segment_type.map(v=>[v,v==='Complementary'?'Complimentary':v]));
const meals={'Meal Plan 1':'Breakfast','Meal Plan 2':'Half board','Meal Plan 3':'Full board','Not Selected':'None'};
select('meal',pack.categories.type_of_meal_plan.map(v=>[v,meals[v]]));
function liveScore(){
 const x={...selected.x};
 $('marker').style.left=pct(cut);
 if(!$('inputs').checkValidity()){
  text('risk','—');text('verdict','Check the input range');text('ref','Use 0–443 days and €0–540 per night.');$('fill').style.width='0%';return
 }
 let changed=false;
 for(const [id,key] of Object.entries(controls)){
  const v=$(id).value;
  x[key]=typeof x[key]==='number'?Number(v):v;
  if(x[key]!==selected.x[key])changed=true;
 }
 const p=changed?predict(x):selected.p;
 text('risk',pct(p));$('fill').style.width=pct(p,5);
 text('verdict',p>=cut?(limit?'Eligible for review':'Flag for review'):'Below the threshold');
 text('ref',`${pct(cut,0)} threshold · ${changed?'Original score '+pct(selected.p):'Original booking'} · ${euro(selected.n*x.avg_price_per_room,2)} quoted value`);
}
function loadExample(r){
 selected=r;
 for(const [id,key] of Object.entries(controls))$(id).value=r.x[key];
 text('example',`${r.id} · Arrives ${prettyDate(r.arrival)} ${r.x.arrival_year} · ${r.n} night${r.n===1?'':'s'} · ${r.x.no_of_adults+r.x.no_of_children} guest${r.x.no_of_adults+r.x.no_of_children===1?'':'s'} · ${r.x.room_type_reserved.replace('_',' ')}`);
 liveScore();
}
$('inputs').oninput=liveScore;$('inputs').onsubmit=e=>e.preventDefault();
action('restore',()=>loadExample(selected));
const examples=[0,Math.floor(total*.5),rows.findIndex(r=>r.id==='INN10134'),Math.floor(total*.10),rows.findIndex(r=>r.id==='INN07653')];
let seq=0;
action('random',()=>{loadExample(rows[examples[seq++%examples.length]]||rows[0]);showQueue()});
let nights,gross;
function scenario(){
 const recovered=+$('recovered').value/100,discount=+$('discount').value/100,cost=+$('cost').value;
 text('resVal',pct(recovered,0));text('discVal',pct(discount,0));text('costVal',euro(cost));
 const sales=gross*recovered*(1-discount),staff=alerts.length*cost,net=sales-staff;
 const breakeven=gross*(1-discount)>0?staff/(gross*(1-discount)):Infinity;
 const extra=!alerts.length?'No alerts to act on.':staff===0?'Review cost is set to zero.':breakeven>1?'Even reselling every eligible night would not cover these costs.':`Break-even requires reselling ${pct(breakeven)} of eligible nights at this discount.`;
 html('money',`<div>Extra room nights resold <b>${(nights*recovered).toFixed(1)}</b></div><div>Added room sales <b>${euro(sales)}</b></div><div>Review costs <b>${euro(staff)}</b></div><span class="tag">Estimated net contribution</span><strong class="${net<0?'loss':''}">${euro(net)}</strong><small>${extra}</small>`);
}
for(const id of ['recovered','discount','cost'])$(id).oninput=scenario;
action('resetMoney',()=>{for(const id of ['recovered','discount','cost'])$(id).value=$(id).defaultValue;scenario()});
function threshold(value,dailyLimit=limit){
 limit=dailyLimit;
 $('maxCalls').value=limit;$('deskLimit').value=limit;
 cut=value/100;
 $('cutoff').value=value;$('deskCut').value=value;text('cutoffValue',pct(cut,0));
 eligible=rows.filter(r=>r.p>=cut);
 const daily=new Map();
 alerts=limit?eligible.filter(r=>{
  const rank=(daily.get(r.booked)||0)+1;
  daily.set(r.booked,rank);
  return rank<=limit;
 }):eligible;
 const hits=alerts.filter(r=>r.y===1),tp=hits.length,fp=alerts.length-tp,fn=actual-tp,tn=total-actual-fp;
 counts={tp,fp,fn,tn};
 const precision=pct(tp/alerts.length),recall=pct(tp/actual),accuracy=pct((tp+tn)/total);
 html('liveMetrics',metric(fmt(alerts.length),'Alerts',pct(alerts.length/total)+' of bookings')+metric(precision,'Precision','Alerts that cancelled')+metric(recall,'Recall','Cancellations flagged')+metric(accuracy,'Accuracy','All correct decisions'));
 for(const [k,v] of Object.entries(counts))html(k,`<b>${fmt(v)}</b><span>${errors[k][0]}</span>`);
 showError(currentError);
 const workload=alerts.length?`At ${pct(cut,0)}, staff would review <b>${fmt(alerts.length)} bookings</b> to find <b>${fmt(tp)} cancellations</b>. ${fmt(fp)} guests on the list kept their bookings. ${fmt(fn)} cancellations went unflagged.`:'This threshold produces no alerts. Precision is undefined because no one is flagged.';
 const capacity=limit?` Of ${fmt(eligible.length)} qualifying bookings, ${fmt(eligible.length-alerts.length)} fell outside the daily limit.`:'';
 html('tradeoff',workload+capacity+' <b>Try 20%, then 80%.</b> Which workload could the front desk handle?');
 page=0;showQueue();liveScore();
 nights=hits.reduce((a,r)=>a+r.n,0);
 gross=hits.reduce((a,r)=>a+Math.round(r.amount*100),0)/100;
 html('exposure',`<a href="#thresholdLab">${pct(cut,0)} threshold${limit?' · max '+limit+'/day':''}</a> · <strong>${fmt(tp)}</strong> flagged cancellations · <strong>${fmt(nights)}</strong> nights · <strong>${euro(gross)}</strong> booked value`);
 scenario();
}
$('cutoff').oninput=e=>threshold(+e.target.value);
$('deskCut').onchange=e=>threshold(+e.target.value);
action('reset',()=>threshold(60,0));
cut=s.threshold;loadExample(selected);threshold(Math.round(100*cut));handleScroll();

