(function(){
  'use strict';
  const G=window.SightlineGeometry;
  const by=id=>document.getElementById(id);
  const modes=[...document.querySelectorAll('[data-mode]')];
  const s={t:1.4,gap:2,mode:'yield',speed:.5,angle:'street',tab:'replay'};
  const reduce=matchMedia('(prefers-reduced-motion: reduce)');
  const street=by('street'),eye=by('eye');
  const grip=by('grip');
  let drag=null,scale;
  const fmt=n=>n.toFixed(2)+' s';
  const metres=n=>+n.toFixed(1)+' m';
  let view,review,animation=0,inMotion=false,raf=0,previous='';
  const info={
    yield:['Driver’s view','Why would the next lane still move?',
      'This crossing has no signal. The van yields to someone walking. A car in the next lane can approach without seeing who the van stopped for.'],
    bike:['Rider’s view','What changes for someone on a two-wheeler?',
      'A rider can take a different line through the lane. Here the rider is higher, closer to the van’s side and travelling more slowly. The view clears at a different time even though the pedestrian’s walk stays the same.'],
    red:['Stopped car','Both lanes stopped. What’s left to flag?',
      'A person can still be hidden. With both vehicles stationary, this replay has no second vehicle approaching, so the monitor records no moving encounter. A turning vehicle would be a separate case.']
  };
  function size(c){
    const r=c.getBoundingClientRect(),d=Math.min(1.8,devicePixelRatio || 1);
    const w=Math.round(r.width*d),h=Math.round(r.height*d);
    if(!w||!h)return;
    if(c.width!==w || c.height!==h){c.width=w;c.height=h;}
  }
  function explain(m){
    const pv=G.modes[s.mode],red=s.mode==='red',atBase=Math.abs(s.gap-G.base)<1e-6;
    const gap=atBase?10:s.gap;
    const b=atBase?G.compare(10,s.mode):m;
    const descriptor=info[s.mode];
    by('cameraName').textContent=descriptor[0];by('scenarioTitle').textContent=descriptor[1];by('scenarioText').textContent=descriptor[2];
    by('parameters').textContent='The walker moves at 1.4 m/s. The viewpoint starts '+(-pv.x)+' m before the crossing centre, '+pv.z+' m from the curb and '+pv.y+' m high. '+(red?'It stays still.':'It moves at '+pv.speed+' m/s ('+(pv.speed*3.6).toFixed(1)+' km/h).')+' The van’s front is '+metres(s.gap)+' before the centre, and its rectangular envelope measures 4.8 × 2.2 × 2.55 m.';
    by('sensitivity').textContent='If the van sits 20 cm to either side of its modelled path, the first clear line to the torso ranges from '+fmt(m.sensitivity[0])+' to '+fmt(m.sensitivity[1])+'. This tests one assumption at a time.';
    by('pixels').textContent=view.measure?'Body in view is the share of the projected silhouette unblocked by the van. We render the posed walker twice at a 1280 × 720 reference resolution, once with the 3D van and once without it, then count silhouette pixels. Limbs can appear before the torso point clears.':'This browser is showing a plan because WebGL 2 is unavailable. Only the torso line is measured.';
    by('delta').textContent=red?'Both stopped':fmt(b.earlier)+' earlier';
    by('chosen').textContent='At '+metres(gap);
    by('baseline').style.width=100*b.baseline/G.duration+'%';
    by('changed').style.width=100*b.current/G.duration+'%';
    by('referenceTime').textContent=fmt(b.baseline);
    by('changedTime').textContent=fmt(b.current);
    by('impact').textContent='First clear view of the torso';
    by('insight').innerHTML=red?'Moving the van changes the sightline. <b>No vehicle is approaching</b> in the adjacent lane.':
      'At <b>'+metres(gap)+'</b> the '+(s.mode==='bike'?'rider':'driver')+' gets a clear line to the torso <b>'+b.metres.toFixed(1)+' m</b> farther from the crossing than at 2 m. '+(atBase?'Try it on the same frame.':'The amber section shows time hidden.');
    by('gapValue').value=s.gap.toFixed(1)+' m';
    by('gap').value=s.gap;
    by('gap').setAttribute('aria-valuetext',s.gap.toFixed(1)+' metres before the centre');
    by('gapbar').style.setProperty('--gap',((s.gap-2)*10)+'%');
    by('move').querySelector('span').textContent=Math.abs(s.gap-10)<.01?'Return van to 2 m':'Move van to 10 m';
    by('tick').style.left=(m.current/G.duration*100)+'%';
    by('tick').title='Torso clears at '+fmt(m.current);
    by('firstVisible').textContent=m.current<=.005?'Clear from the curb':'Torso clears at '+fmt(m.current);
    street.setAttribute('aria-label','The van stops '+metres(s.gap)+' from the crossing centre. '+descriptor[2]);
    modes.forEach(b=>b.setAttribute('aria-pressed',b.dataset.mode===s.mode));
  }

  function draw(){
    if(!view||s.tab!=='replay')return;
    const frame=G.scene(s.t,s.gap,s.mode);
    const key=s.mode+':'+s.gap;
    if(key!==previous){explain(G.compare(s.gap,s.mode));previous=key;}
    const projected=view.draw(street,frame,{angle:s.angle});
    grip.hidden=!projected?.drag;
    if(projected?.drag){
      const [x,y,dx,w,h]=projected.drag;
      scale=dx*street.clientWidth/street.width;
      Object.assign(grip.style,{left:100*x/street.width+'%',top:100*y/street.height+'%',
        width:100*w/street.width+'%',height:100*h/street.height+'%'});
    }
    view.draw(eye,frame,{angle:'eye'});
    const f=view.measure?view.measure(frame).fraction:null;
    const percent=f===null?null:f===0?'0%':f===1?'100%':f<.01?'<1%':f>.99?'>99%':Math.round(f*100)+'%';
    const hidden=f===null?frame.hidden:f===0;
    const clear=f===null?!frame.hidden:f===1;
    const text=f===null?(hidden?'Torso hidden':'Torso clear'):(hidden?'Hidden by the van':clear?'Fully in view':'Partly in view');
    by('visibility').textContent=text;
    by('percentBox').hidden=f===null;
    by('percent').textContent=percent;
    by('observation').className='observation '+(clear?'clear':hidden?'':'part');
    by('iris').setAttribute('href',hidden?'#i-hide':'#i-eye');
    by('streetLegend').querySelector('.key:last-child i').classList.toggle('clear',!frame.hidden);
    eye.setAttribute('aria-label',info[s.mode][0]+' at '+fmt(s.t)+'. '+text+'. '+(percent?percent+' of the walker.':''));
    by('current').textContent=s.t.toFixed(2);
    by('time').value=s.t;
    by('time').setAttribute('aria-valuetext',fmt(s.t)+'. '+text);
    by('time').parentElement.style.setProperty('--played',s.t/G.duration*100+'%');
  }
  function resize(){
    if(s.tab!=='replay')return;
    size(street);size(eye);
    by('gapbar').style.setProperty('--railW',by('gapbar').clientWidth+'px');
    draw();
  }
  function stop(){
    cancelAnimationFrame(raf);animation++;inMotion=false;
    by('play').querySelector('use').setAttribute('href','#i-play');
    by('play').setAttribute('aria-label','Play simulation');
  }
  function toggle(){
    if(inMotion){stop();return;}
    stop();
    if(s.t>G.duration-.01)s.t=0;
    const t0=s.t,start=performance.now(),id=animation;
    inMotion=true;
    by('play').querySelector('use').setAttribute('href','#i-pause');
    by('play').setAttribute('aria-label','Pause simulation');
    function tick(now){
      if(id!==animation)return;
      s.t=G.clamp(t0+(now-start)*s.speed*.001,0,G.duration);
      draw();
      if(s.t<G.duration)raf=requestAnimationFrame(tick);else stop();
    }
    raf=requestAnimationFrame(tick);
  }
  function move(){
    stop();
    const g=s.gap,target=Math.abs(s.gap-10)<.01?2:10,start=performance.now(),id=animation;
    const tick=now=>{
      if(id!==animation)return;
      const u=reduce.matches?1:G.clamp((now-start)/830,0,1);
      s.gap=Math.round(10*(g+(target-g)*u*u*(3-2*u)))/10;
      draw();
      if(u<1)raf=requestAnimationFrame(tick);
    };
    raf=requestAnimationFrame(tick);
  }
  function scenario(mode,reset=false){
    stop();s.mode=mode;
    if(reset){s.t=1.4;s.gap=2;s.angle='street';setAngle();}
    previous='';draw();
  }
  function setAngle(){
    const map=s.angle==='map';
    by('plan').setAttribute('aria-pressed',map);
    by('plan').querySelector('span').textContent=map?'3D view':'Plan view';
    by('lensName').textContent=view?.kind==='diagram'?'Plan · WebGL off':map?'Plan view':'Street view';
    by('angles').hidden=view?.kind==='diagram';
  }
  function route(){
    stop();review?.pause();
    const name=location.hash.slice(1);
    s.tab=['evidence','cameras'].includes(name)?name:'replay';
    document.querySelectorAll('.tab').forEach(el=>el.hidden=el.id!==s.tab);
    document.querySelectorAll('nav a').forEach(a=>{
      if(a.hash==='#'+s.tab)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');
    });
    if(s.tab==='replay'&&!view){view=window.SightlineRenderer();setAngle();document.body.dataset.ready=view.kind;}
    if(s.tab==='cameras')review?.show();
    resize();window.scrollTo(0,0);
  }
  function start(){
    review=window.SightlineDesk?.(window.SightlineData);
    by('play').onclick=toggle;
    by('restart').onclick=()=>{stop();s.t=0;toggle();};
    by('speed').onclick=()=>{
      const playing=inMotion;stop();s.speed=s.speed===.5?1:s.speed===1?.25:.5;
      by('speed').textContent=s.speed+'×';if(playing)toggle();
    };
    by('time').oninput=e=>{stop();s.t=+e.target.value;draw();};
    by('gap').oninput=e=>{stop();s.gap=+e.target.value;draw();};
    by('move').onclick=move;
    grip.onpointerdown=e=>{
      if(!e.isPrimary || e.button!==0)return;
      stop();grip.setPointerCapture(e.pointerId);
      drag={x:e.clientX,gap:s.gap};grip.dataset.dragging='';
    };
    grip.onpointermove=e=>{
      if(!drag||!grip.hasPointerCapture(e.pointerId))return;
      drag.gap=G.clamp(drag.gap+(e.clientX-drag.x)/scale,2,12);drag.x=e.clientX;
      s.gap=Math.round(drag.gap*10)/10;draw();
    };
    grip.onlostpointercapture=()=>{drag=null;delete grip.dataset.dragging;};
    by('reset').onclick=()=>scenario(s.mode,true);
    by('plan').onclick=()=>{s.angle=s.angle==='street'?'map':'street';setAngle();draw();};
    modes.forEach(b=>b.onclick=()=>scenario(b.dataset.mode));
    by('tryBike').onclick=()=>scenario('bike',true);
    by('tryRed').onclick=()=>scenario('red',true);
    window.addEventListener('hashchange',route);
    window.addEventListener('resize',resize);
    new ResizeObserver(resize).observe(street);
    document.addEventListener('visibilitychange',()=>{if(document.hidden){stop();review?.pause();}});
    document.addEventListener('keydown',e=>{
      if(document.querySelector('dialog[open]')||e.altKey||e.ctrlKey||e.metaKey||
        e.target.closest('a,input,select,textarea,summary,button')||s.tab!=='replay')return;
      if(e.code==='Space'){e.preventDefault();toggle();}
      if(['ArrowRight','ArrowLeft'].includes(e.code)){
        e.preventDefault();stop();s.t=G.clamp(s.t+(e.code==='ArrowRight'?.05:-.05),0,G.duration);draw();
      }
    });
    for(const el of document.querySelectorAll('dialog')){
      el.querySelector('.close').onclick=()=>el.close();
      el.addEventListener('click',e=>{if(e.target===el && !el.contains(document.elementFromPoint(e.clientX,e.clientY)?.parentNode))el.close();});
    }
    by('creditsLink').onclick=()=>{stop();review?.pause();by('credits').showModal();};
    by('toEvidence').onclick=()=>by('credits').close();
    by('watch').onclick=()=>{
      stop();review?.pause();by('filmPanel').showModal();
      by('film').play().catch(()=>{by('film').controls=true;});
    };
    by('filmPanel').onclose=()=>by('film').pause();
    setAngle();route();
    document.body.dataset.ready=view?.kind||'document';
  }
  document.fonts.ready.then(start);
})();
