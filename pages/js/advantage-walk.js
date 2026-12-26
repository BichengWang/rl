// Figure: PPO and GRPO side by side, nine steps.
(()=>{
const root=document.getElementById('advwalk'), q=s=>root.querySelector(s);
const p=q('#awP'),g=q('#awG'),play=q('#awPlay'),prev=q('#awPrev'),next=q('#awNext');
let step=0, batch=0, timer=null, moving=false;
const titles=['Sample answers to “2 + 3 = ?”','Score the final answers','Find the baseline','Measure the prediction error','Calculate advantages','Assign credit to tokens','Start the policy update','Recheck the same token','Clip the policy objective'];
const notes=[
'The frozen policy samples both sets. PPO shows one response from a batch.',
'The verifier gives 1 for a correct answer and 0 otherwise.',
'PPO predicts the return before each token. GRPO averages the four scores.',
'PPO adds the reward to the change in predicted value. GRPO subtracts the group mean.',
'PPO adds 95% of the next advantage to each error. GRPO divides each difference by the group SD.',
'PPO has one advantage per token. Each GRPO response shares one advantage across its tokens.',
'The current and old probabilities match. The advantage still gives a gradient.',
'After an example update, both methods divide the new probability by the frozen one.',
'Beyond the favorable clip limit, this token gives no further policy gradient.'
];
const colors={h:'var(--hue)',f:'var(--foreground)',b:'var(--border)',m:'var(--muted-foreground)'};
const fmt=(n,k=2)=>(n+Math.sign(n)*Number.EPSILON).toFixed(k).replace('-','−'), sign=(n,k=2)=>(n>0?'+':'')+fmt(n,k);
function scene(el,label){
 const w=Math.floor(el.getBoundingClientRect().width), h=321;
 let out='';
 function text(x,y,v,cl='',anchor='middle'){
  out+='<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" dominant-baseline="central" class="'+cl+'">'+v+'</text>';
 }
 function box(x,y,b,d,alpha=.12,color=colors.h){
  out+='<rect x="'+(x-b/2)+'" y="'+(y-d/2)+'" width="'+b+'" height="'+d+'" rx="6" fill="'+color+'" fill-opacity="'+alpha+'"/>';
 }
 function line(path,active=false,lag=0){
  out+='<path d="'+path+'" fill="none" stroke="'+(active?colors.h:colors.b)+'" stroke-width="'+(active?2:1.4)+'" '+(active&&moving?'class="trace" pathLength="1" style="--lag:'+lag+'ms"':'')+'/>';
 }
 function group(on,delay,dx,dy,fn){
  out+='<g '+(on&&moving?'class="fly" style="--lag:'+delay+'ms;--dx:'+dx+'px;--dy:'+dy+'px"':'')+'>';fn();out+='</g>';
 }
 function dot(x,y,r=4){out+='<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+colors.h+'"/>'}
 function finish(){
  el.innerHTML='<svg class="awSvg" role="img" aria-label="'+label+'" viewBox="0 0 '+w+' '+h+'" xmlns="http://www.w3.org/2000/svg">'+out+'</svg>';
 }
 return {w,text,box,line,group,dot,finish};
}
function draw(animate){
 moving=animate;
 const rows=batch?[['The','sum','is','4'],['I','get','a','5'],['My','answer','is','5'],['It','must','be','5']]:[['The','sum','is','5'],['I','get','a','4'],['My','answer','is','5'],['It','must','be','6']];
 const rewards=rows.map(r=>Number(r[3]==='5')),r=[0,0,0,rewards[0]],v=[.3,.4,.5,.9,0];
 const td=r.map((a,i)=>a+v[i+1]-v[i]),adv=[];
 for(let i=3;i>=0;i--)adv[i]=td[i]+.95*(adv[i+1]||0);
 const mean=rewards.reduce((a,b)=>a+b)/4,center=rewards.map(a=>a-mean),sd=Math.sqrt(center.reduce((s,x)=>s+x*x,0)/4),ga=center.map(a=>a/sd);
 q('#awCounter').textContent=(step+1)+' / 9';
 q('#awTitle').textContent=titles[step];
 q('#awNote').textContent=notes[step];
 q('.progress').setAttribute('aria-valuenow',step+1);
 q('.progress-bar').style.width=(step+1)*100/9+'%';
 prev.disabled=step===0;next.disabled=step===8;
 play.textContent=timer?'Pause':step===8?'Replay':'Play';
 q('#awEnd').hidden=step!==8;
 q('#awBatch').textContent=batch?'First batch':'Next batch';
 q('#awHint').textContent=batch?'Two correct answers out of four':'Three correct answers, first answer wrong';
 q('#awPLabel').textContent=step>=6?'First answer · last token':'One sampled answer';
 q('#awGLabel').textContent=step>=6?'First answer · last token':'Four sampled answers';
 if(step>=6){
   function update(el,a,name){
    const {w,text,box,line,group,dot,finish}=scene(el,name+' policy update, last token '+rows[0][3]+', advantage '+sign(a,3));
    const base=batch ? .2 : .5,ratio=1+(batch?-1:1)*(step===6?0:step===7 ? .1 : .3);
    const clipped=Math.min(1.2,Math.max(.8,ratio)),obj=Math.min(a*ratio,a*clipped);
    box(w/2,28,w-4,36,.1);
    text(12,28,'Token “'+rows[0][3]+'”','focus','start');text(w-12,28,'Advantage  '+sign(a,3),'focus','end');
    text(w*.23,71,'Old probability','minor');text(w*.77,71,'Current probability','minor');
    text(w*.23,96,fmt(base),'focus');text(w/2,96,'→','minor');
    group(true,0,0,-8,()=>text(w*.77,96,fmt(base*ratio),'focus'));
    const x=n=>18+(w-36)*(n-.6)/.8;
    text(w/2,131,'Probability ratio   '+fmt(ratio),'focus');
    box(w/2,171,x(1.2)-x(.8),28,.13);
    line('M18 171H'+(w-18));
    [.8,1,1.2].forEach(t=>{line('M'+x(t)+' 157v28');text(x(t),201,fmt(t,1),'minor')});
    const old=step===8?(batch ? .9 : 1.1):1;
    group(true,0,x(old)-x(ratio),0,()=>dot(x(ratio),171,6));
    text(w/2,227,'Clip range  0.8 – 1.2','minor');
    line('M0 249H'+w);
    text(3,272,'Policy objective','minor','start');text(w-3,272,sign(obj,3),'focus','end');
    group(true,260,0,8,()=>{box(w/2,304,w-4,32,.13);text(w/2,304,step===8?'Clipped at '+fmt(clipped,1)+'  ·  Flat gradient':a>0?'Increase token probability ↑':'Decrease token probability ↓','focus')});
    finish();
   }
   update(p,adv[3],'PPO');update(g,ga[0],'GRPO');return;
 }
 {
 const {w,text,box,line,group,dot,finish}=scene(p,'PPO, '+rows[0].join(' ')+(step>=4?', token advantages '+adv.map(a=>sign(a,4)).join(', '):''));
 const x=i=>(i+.5)*w/4, bw=w/4-9;
 for(let i=0;i<3;i++)line('M'+(x(i)+bw/2)+' 49h9');
 rows[0].forEach((a,i)=>{
    text(x(i),16,'Token '+(i+1),'minor');
    group(step===0,i*180,-10,0,()=>{box(x(i),49,bw,32,.15);text(x(i),49,a,'focus')});
 });
 if(step===0){
   text(w/2,104,'Saved token probabilities','minor');
   line('M'+x(0)+' 136H'+x(3),true);
   rows[0].forEach((_,i)=>group(true,180*i,-9,0,()=>dot(x(i),136)));
   [.32,.74,.91,batch ? .20 : .50].forEach((a,i)=>group(true,180*i,0,-8,()=>text(x(i),161,fmt(a),'focus')));
   text(w/2,222,'1 response  ·  4 tokens','focus');
 }else{
  const levels=[
   ['Reward',r.map(String)],
   ['Critic value before each token',v.slice(0,4).map(a=>fmt(a,1))],
   ['TD error',td.map(a=>sign(a,1))],
   ['Advantage  ·  GAE',adv.map(a=>sign(a,4))]];
  for(let j=0;j<4;j++){
    const y=86+j*59;
    if(step<j+1)continue;
    const active=step===j+1||(j===3&&step===5);
    text(3,y,levels[j][0],active?'focus':'minor','start');
    levels[j][1].forEach((a,i)=>{
     const reverse=j===3;
     group(active,reverse?(3-i)*390:i*125,reverse&&i<3?26:0,reverse?0:-11,()=>{
       if(active)box(x(i),y+25,bw,28,.14);
       text(x(i),y+25,a,active?'focus':'');
     });
    });
  }
  if(step===1)text(w/2,170,'Final score at the last token','minor');
  if(step===2)text(w/2,225,'Terminal value  0','minor');
  if(step===3)text(w/2,283,'Last token  ·  '+r[3]+' reward, 0.9 predicted','minor');
  if(step>=4){
    line('M'+x(3)+' 311H'+x(0),true,100);
    text(x(0),310,'←','focus');
    text(w-4,263,'γ = 1  ·  λ = 0.95','minor','end');
  }
 }
 finish();
 }
 {
 const {w,text,box,line,group,dot,finish}=scene(g,'GRPO, '+rows.map((a,i)=>a.join(' ')+(step>=1?', reward '+rewards[i]:'')+(step>=4?', advantage '+sign(ga[i],3):'')).join('. '));
 const section=w-86, x=i=>24+(i+.5)*section/4,y=i=>51+i*46;
 const col=section/4-4;
 text(24,16,step===5?'Token advantages':'Sampled tokens','minor','start');
 text(w-31,16,step===0?'ID':step===1||step===2?'Score':step===3?'Diff.':'Adv.','minor');
 line('M8 '+y(0)+'V'+y(3));dot(8,120,4);
 rows.forEach((row,i)=>{
   line('M8 '+y(i)+'H22',step===0,i*100);
   row.forEach((a,k)=>{
    group(step===0||step===5,step===5?(3-k)*170+i*70:k*120+i*90,step===5?22:-12,0,()=>{
     box(x(k),y(i),col,32,step===5 ? .16 : .1,step===5&&ga[i]<0?colors.m:colors.h);
     text(x(k),y(i),step===5?sign(ga[i],2):a,step===5?'focus':'');
    });
   });
   group(step>0&&step<5,i*125,-12,0,()=>{
     if(step>0)box(w-31,y(i),58,32,.15);
     text(w-31,y(i),step===0?'#'+(i+1):step<3?rewards[i]:step===3?sign(center[i]):sign(ga[i],2),'focus');
   });
 });
 line('M0 220H'+w);
 if(step<2){
  text(w/2,250,step===0?'1 prompt  ·  4 independent samples':rewards.reduce((a,b)=>a+b)+' of 4 correct','focus');
  text(w/2,284,step===0?'Same frozen policy for all four':'One score per response','minor');
 }else{
  group(step===2,180,0,-16,()=>{
    text(w*.25,244,'Group mean','minor');text(w*.75,244,'Population SD','minor');
    text(w*.25,269,fmt(mean),'focus');text(w*.75,269,fmt(sd,3),'focus');
  });
  text(w/2,305,['','','No critic needed','Difference from the mean','Standardized scores','Same credit across each row'][step],'minor');
 }
 finish();
 }
}
function stop(){if(timer!==null)clearInterval(timer);timer=null}
function advance(n){stop();step=n;draw(true)}
play.onclick=()=>{
 if(timer!==null){stop();play.textContent='Play';return}
 const restart=step===8;
 if(restart)step=0;
 timer=setInterval(()=>{step++;if(step===8)stop();draw(true)},4100);
 if(restart)draw(true);else play.textContent='Pause';
};
prev.onclick=()=>advance(Math.max(0,step-1));
next.onclick=()=>advance(Math.min(8,step+1));
q('#awBatch').onclick=()=>{batch=1-batch;advance(0)};
let lastWidth=0;
new ResizeObserver(()=>{const w=p.clientWidth;if(w!==lastWidth){lastWidth=w;draw(false)}}).observe(p);
draw(false);
})();
