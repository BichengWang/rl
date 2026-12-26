// Figure: why clipping stops the push at a ratio of 1.2.
(()=>{
const root=document.getElementById('clipwalk'), buttons=Array.from(root.querySelectorAll('button')), holder=root.querySelector('#clipdrawing'),caption=root.querySelector('#clipcaption');
let current=2,previous=.65,last=0;
function draw(animate){
 const w=Math.floor(holder.getBoundingClientRect().width);
 if(w<1)return;
 last=w;
 const p=[.5,.55,.65][current], cap=.6, used=Math.min(cap,p), span=w-4;
 const x=v=>2+v*span;
 let s='';
 function text(at,y,word,cls='',anchor='start'){
  s+='<text x="'+at+'" y="'+y+'" class="'+cls+'" text-anchor="'+anchor+'">'+word+'</text>';
 }
 function bar(y,start,end,tone,op,oldStart=start,oldEnd=end){
  s+='<rect x="'+x(start)+'" y="'+y+'" width="'+((end-start)*span)+'" height="14" fill="var(--'+tone+')" fill-opacity="'+op+'">';
  if(animate && !window.matchMedia('(prefers-reduced-motion: reduce)').matches){
   s+='<animate attributeName="width" from="'+((oldEnd-oldStart)*span)+'" to="'+((end-start)*span)+'" dur=".5s" fill="freeze"/>';
  }
  s+='</rect>';
 }
 function row(y,name,value,n,old,tone){
  text(2,y,name);text(w-2,y,value,'value','end');
  bar(y+10,0,1,'muted-foreground',.1);
  bar(y+10,0,n,tone,.88,0,old);
 }
 function limit(y0,y1,yLabel,label){
  s+='<line x1="'+x(cap)+'" x2="'+x(cap)+'" y1="'+y0+'" y2="'+y1+'" stroke="var(--foreground)" stroke-width="1.4"/>';
  text(x(cap),yLabel,label,'sub','middle');
 }
 row(21,'Old probability · frozen','50%',.5,.5,'muted-foreground');
 row(79,'Current probability',Math.round(p*100)+'%',p,previous,'viz-series-1');
 limit(84,112,130,'60% threshold');
 row(169,'Probability ratio',(p*2).toFixed(2)+'×',p,previous,'viz-series-1');
 row(227,'Objective · advantage +1',(used*2).toFixed(2),used,Math.min(previous,cap),'viz-series-2');
 limit(233,260,278,'1.20 ceiling');
 if(p>cap){
   bar(237,cap,p,'muted-foreground',.24,cap,Math.max(previous,cap));
   if(w>440)text(w-1,278,'+0.10 ignored','sub','end');
 }
 holder.innerHTML='<svg class="cdiagram" viewBox="0 0 '+w+' 288" role="img" aria-label="Old probability 50 percent, current probability '+Math.round(100*p)+' percent, ratio '+(2*p).toFixed(2)+', objective '+(used*2).toFixed(2)+'">'+s+'</svg>';
 buttons.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===current)));
 caption.textContent=['At 50%, increasing the probability increases the objective.','At 55%, this token still pushes its probability up.','At 65%, this token’s clipped objective has zero slope.'][current];
 previous=p;
}
buttons.forEach((button,index)=>button.addEventListener('click',()=>{current=index;draw(true)}));
draw(false);
new ResizeObserver(()=>{if(Math.floor(holder.getBoundingClientRect().width)!==last)draw(false)}).observe(holder);
})();
