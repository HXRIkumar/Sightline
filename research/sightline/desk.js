(function(root){
  'use strict';
  const el=id=>document.getElementById(id);
  const html=(name)=>'<svg aria-hidden="true"><use href="#i-'+name+'"/></svg>';
  const f=(a,places=1)=>Number(a).toFixed(places);
  const escape=a=>String(a).replace(/[&<>"']/g,x=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[x]));
  const views=['car','drone','roadside'];
  const labels={car:'Car',drone:'Drone',roadside:'Roadside'};
  const colour={model:'#ffce57',source:'#49edd9',lost:'#ff6e5d',paper:'#f6f6ec',violet:'#d6b1ff'};
  const moduleTitle='Sightline';
  function download(obj,file){
    const url=URL.createObjectURL(new Blob([JSON.stringify(obj,null,2)],{type:'application/json'}));
    const a=document.createElement('a');a.href=url;a.download=file;document.body.append(a);a.click();a.remove();
    setTimeout(()=>URL.revokeObjectURL(url),5000);
  }
  function box(item,style,prefix){
    const [x,y,x2,y2,p]=item;
    const w=x2-x,h=y2-y,t=Math.max(26,y),cred=typeof p==='number'?Math.round(p*100)+'%':'';
    return '<g fill="none" stroke="'+style+'" stroke-width="3"><rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="2"/>'+
      (prefix?'<rect x="'+x+'" y="'+(t-25)+'" width="55" height="23" fill="'+style+'" />'+
       '<text x="'+(x+3)+'" y="'+(t-7)+'" fill="#132f37" stroke="none" font-size="17" font-weight="750">'+cred+'</text>':'')+'</g>';
  }
  function marker(point,i,id,points,mode){
    if(!point)return '';
    const [x,y]=point, target=i===4||i===5, fill=target?colour.model:colour.source;
    let dx=0,dy=mode==='flow'?-12:-63;
    if(id==='drone'){dy=-23;dx=i%2===0?-43:42;}
    if(id==='roadside'&&i===2){dx=-47;dy=-77;}
    if(id==='roadside'&&i===4){dx=-34;dy=46;}
    if(id==='roadside'&&i===3){dx=27;dy=-64;}
    if(id==='car'&&i===4){dx=29;dy=-65;}
    if(id==='car'&&i===5){dx=-29;dy=-97;}
    if(mode==='flow'){
      const path=points.filter(Boolean).map(p=>p.join(',')).join(' ');
      return '<polyline points="'+path+'" fill="none" stroke="#10282a77" stroke-width="7"/>'+
        '<polyline points="'+path+'" fill="none" stroke="'+fill+'" stroke-width="3" stroke-linejoin="round"/>'+
        '<circle cx="'+x+'" cy="'+y+'" r="8" fill="'+fill+'" stroke="#18343b" stroke-width="2"/>';
    }
    return '<g stroke="#163035" stroke-width="2"><path d="M'+x+' '+y+' l'+dx+' '+dy+'" stroke-width="5"/>'+
      '<path d="M'+x+' '+y+' l'+dx+' '+dy+'" stroke="'+fill+'" stroke-width="2.5"/>'+
      '<circle cx="'+x+'" cy="'+y+'" r="6" fill="'+fill+'"/><circle cx="'+(x+dx)+'" cy="'+(y+dy)+'" r="16" fill="'+fill+'"/>'+
      '<text text-anchor="middle" x="'+(x+dx)+'" y="'+(y+dy+7)+'" fill="#142e34" stroke="none" font-size="21" font-weight="800">'+(i+1)+'</text></g>';
  }

  root.SightlineDesk=function(data) {
    if(!data)return {show(){el('desk').textContent='Camera data unavailable. Restore the complete study folder to use this page.';},pause(){}};
    const container=el('desk');
    const S={study:'pair',open:false,answer:'',frame:133,mode:'marks',selected:'car',threshold:.5,local:0,group:'crossing',
      source:true,detector:true,ready:false,shown:false};
    const key='sightline-reviews-1-'+data.manifest.input;
    let records=[],storage=true,token=0,playing=false,timer,seekId=0;
    try{
      const list=JSON.parse(localStorage.getItem(key)||'[]');
      if(!Array.isArray(list))throw Error();
      records=list.filter(item=>item&&typeof item.id==='string'&&typeof item.note==='string');
    }catch{storage=false;}
    const groups={
      crossing:{label:'Between two cars',match:m=>m.area==='off'&&m.index<500,start:320,
        title:'Where did the person come from?',
        story:'Compare 318, 320 and 322. A walker appears in the gap between cars. This moving camera alone cannot tell us what either of the drivers ahead saw.'},
      rider:{label:'Mixed traffic',match:m=>m.area==='on',start:888,title:'A person box is only the start',
        story:'Check for a vehicle underneath a person. Separate people riding from people moving on foot before counting crossings.'},
      curb:{label:'At the edge',match:m=>m.area==='off'&&m.index>=1000&&m.index<2000,start:1240,title:'Is this person crossing?',
        story:'Step through the adjacent stills. Judge the person’s motion relative to the curb. The camera moves too. Leave a case uncertain if a few images cannot settle it.'},
      poster:{label:'Billboard',match:m=>m.area==='off'&&m.index>=2000,start:2648,title:'Even a label can be wrong',
        story:'At frame 2648 a class-4 box sits on an image above street level. Treating every box as a person on the road would count a picture.'}
    };
    function options(){
      return '<div class="selectWrap"><label for="conf">Score ≥</label><select id="conf">'+[.25,.5,.75].map(t=>'<option value="'+t+'" '+(S.threshold===t?'selected':'')+'>'+f(t,2)+'</option>').join('')+'</select></div>';
    }
    function reviewForm(){
      return '<div class="reviewForm"><div class="reviewintro"><span class="kicker">Human review</span><h3>Record your reading</h3>'+
        '<p id="reviewRef"></p></div><div class="formControls"><div class="reviewFields"><label>Observation<select id="decision">'+
        ['Uncertain','Person partly hidden','Clear view','Outside camera view','Rider or passenger','Printed image','Other'].map(o=>'<option>'+o+'</option>').join('')+
        '</select></label><label>People crossing<input id="count" type="number" inputmode="numeric" min="0" max="99" step="1" placeholder="Unknown"></label>'+
        '<label>Note<input id="note" type="text" maxlength="360" placeholder="What did you see?"></label></div>'+
        '<div class="saveRow"><button class="primary" id="save">Save observation</button><button class="minor" id="export">'+html('export')+
        'Export JSON</button><span id="saved" role="status"></span></div></div></div>';
    }
    function currentRecord(){
      const whole=S.study==='pair';
      const id=whole?'murcia-'+S.frame:S.local.key;
      return {id,desc:whole?'Murcia · frame '+S.frame+' · three cameras':'Chennai · '+S.local.area+' campus · '+S.local.index};
    }
    function setForm(){
      const {id,desc}=currentRecord();
      const found=records.filter(r=>r.id===id).pop();
      el('reviewRef').textContent=desc;
      el('decision').value=found?.decision||'Uncertain';
      el('count').value=found?.count??'';
      el('note').value=found?.note||'';
      el('saved').textContent=(found?'Saved · ':'')+(storage?'This browser only':'Memory only · export to keep');
      el('export').disabled=!records.length;
    }
    function bindForm(){
      el('save').onclick=()=>{
        if(!el('count').reportValidity())return;
        const {id}=currentRecord();
        const paired=S.study==='pair';
        const record={id,savedAt:new Date().toISOString(),decision:el('decision').value,
          count:el('count').value===''?null:Number(el('count').value),note:el('note').value,
          threshold:S.threshold, revision:1+records.filter(row=>row.id===id).length,
          source:paired?'10.5281/zenodo.18375218':'10.5281/zenodo.21545806',
          frame:paired?S.frame:S.local.key,
          inputs:paired?Object.fromEntries(views.map(v=>[v,{id:data.clips[v].first+S.frame,
            boxes:data.clips[v].boxes[S.frame],previewFps:15,hash:data.clips[v].sha256}])):
            {hash:S.local.sha256,boxes:S.local.boxes,class4:S.local.labels}};
        records.push(record);
        try{if(storage)localStorage.setItem(key,JSON.stringify(records));}catch{storage=false;}
        setForm();
      };
      el('export').onclick=()=>download({project:moduleTitle,version:1,model:data.manifest.model,
        run:data.manifest.input,coordinates:'xyxy pixels, origin top left, 960x540 for Murcia, 960x600 for Chennai. FP32 boxes end in a score. Review counts are independent.',
        records},'sightline-review.json');
      setForm();
    }
    function pause(){
      playing=false;token++;clearTimeout(timer);
      if(el('moviePlay')){
        el('moviePlay').innerHTML=html('play');el('moviePlay').setAttribute('aria-label','Play aligned clips');
      }
    }
    function marksFor(n,id){
      return n===109?data.clips[id].tracks[0]:data.checks[n+285]?.[id]?.marks;
    }

    function overlay(n){
      for(const v of views){
        const clip=data.clips[v],row=clip.boxes[n].filter(d=>d[4]>=S.threshold);
        const points=marksFor(n,v),step=n-clip.seed;
        let drawing='',label='f'+(clip.first+n);
        if(S.open){
          if(S.mode==='marks'&&points){
            drawing=points.map((pt,i)=>marker(pt,i,v,[],'marks')).join('');
            label='7 review marks';
          }else if(S.mode==='detector'){
            drawing=row.map(d=>box(d,colour.model,v===S.selected)).join('');
            label=row.length+' boxes';
          }else if(S.mode==='flow'&&step>=0&&step<25){
            const flow=clip.tracks[step];
            drawing=flow.map((pt,i)=>marker(pt,i,v,clip.tracks.slice(0,step+1).map(a=>a[i]),'flow')).join('');
            label=flow.filter(Boolean).length+' / 7 tracks';
          }
        }
        el(v+'Tag').textContent=label;
        el(v+'Draw').innerHTML=drawing;
      }
      if(!S.open)return;
      el('videoTime').textContent=f(n/15,2)+' s';
      el('videoSeek').value=n;
      el('videoSeek').setAttribute('aria-valuetext','Frame '+n+' at '+f(n/15,2)+' seconds');
      const lo=+el('videoSeek').min,hi=+el('videoSeek').max;
      el('videoSeek').parentElement.style.setProperty('--played',(n-lo)/(hi-lo)*100+'%');
      el('frameId').textContent='f'+String(n).padStart(3,'0');
      el('framePrev').disabled=n<=lo;
      el('frameNext').disabled=n>=hi;
      for(const b of container.querySelectorAll('[data-frame]'))b.setAttribute('aria-pressed',+b.dataset.frame===n);
      const info=el('sceneRead');
      const c=data.checks[n+285];
      if(S.mode==='detector'){
        const counts=views.map(k=>data.clips[k].boxes[n].filter(b=>b[4]>=S.threshold).length);
        info.textContent='Full-frame person boxes at '+f(S.threshold,2)+' · '+views.map((k,j)=>labels[k]+' '+counts[j]).join(' / ')+'. ';
        if(c&&S.threshold===.5)info.textContent+='Distinct group marks covered by separate boxes · '+views.map(k=>c[k].matched.length).join(' / ')+'.';
        else info.textContent+='These may include people outside the crossing or overlapping detections.';
      }else if(S.mode==='flow'){
        info.textContent='Each view starts with seven points at frame 109. The trails follow optical flow. A failed consistency check ends that track.';
      }else if(S.mode==='marks'&&marksFor(n,'car')){
        info.textContent=n===133?'Look at 5 and 6. Their outlines overlap in the car camera. The drone separates them. Amber marks follow this pair.':'The same walker keeps the same number across views. Amber marks show the pair to follow.';
      }else{
        info.textContent='These clips were aligned manually at 15 frames per second. Reference points are available on three selected frames.';
      }
      setForm();
    }
    async function seek(n){
      n=Math.max(0,Math.min(209,Math.round(n)));
      if(S.mode==='flow')n=Math.max(109,Math.min(133,n));
      S.frame=n;
      const gen=++seekId;
      const videos=views.map(v=>el(v+'Video'));
      const goal=(n+.33)/15;
      el('multi').dataset.busy='true';
      try{
        const fixed=[109,121,133].includes(n)&&!playing;
        if(fixed){
          await Promise.all(views.map(v=>{
            const stamp=el(v+'Still'),url='sightline/study/'+v+'-'+n+'.jpg';
            if(stamp.getAttribute('src')!==url)stamp.src=url;
            return stamp.decode();
          }));
        }else await Promise.all(videos.map(video=>new Promise((resolve,reject)=>{
          if(video.readyState>=2&&!video.seeking&&Math.abs(video.currentTime-goal)<.002){resolve();return;}
          let safety;
          function stop(){
            clearTimeout(safety);video.removeEventListener('seeked',end);
            video.removeEventListener('error',fail);video.removeEventListener('loadedmetadata',go);
          }
          function end(){stop();resolve();}
          function fail(){stop();reject(Error('Playback unavailable'));}
          function go(){try{video.currentTime=goal;}catch{fail();}}
          safety=setTimeout(fail,25000);
          video.addEventListener('seeked',end);
          video.addEventListener('error',fail);
          if(video.readyState>=1)go();
          else{
            video.addEventListener('loadedmetadata',go,{once:true});
            if(video.preload==='none'){video.preload='auto';video.load();}
          }
        })));
        if(gen!==seekId||S.study!=='pair')return;
        views.forEach(v=>el(v+'Still').hidden=!fixed);
        S.ready=true;el('multi').dataset.busy='false';el('multi').dataset.shown=String(n);
        el('mediaError').hidden=true;
        overlay(n);
      }catch{
        if(gen!==seekId||S.study!=='pair')return;
        pause();el('mediaError').hidden=false;el('multi').dataset.busy='false';
      }
    }
    function manual(n){
      pause();
      if(S.mode==='marks'&&!marksFor(n,'car'))setMode('raw',false);
      return seek(n);
    }
    function toggleVideo(){
      if(playing){pause();return;}
      if(S.mode==='marks')setMode('raw',false);
      const id=++token;
      playing=true;el('moviePlay').innerHTML=html('pause');el('moviePlay').setAttribute('aria-label','Pause aligned clips');
      const start=+el('videoSeek').min,end=+el('videoSeek').max;
      let n=S.frame>=end?start:S.frame;
      async function tick(){
        if(id!==token||!playing)return;
        const before=performance.now();
        await seek(n);
        if(id!==token||!playing)return;
        if(n>=end){pause();return;}
        n++;
        timer=setTimeout(tick,Math.max(0,(S.mode==='flow'?160:1000/15)-(performance.now()-before)));
      }
      tick();
    }
    function selectView(v){
      S.selected=v;
      views.forEach(k=>{
        const elv=el(k+'View');elv.classList.toggle('bigView',k===v);
        elv.setAttribute('aria-pressed',k===v);
      });
      if(S.ready)overlay(S.frame);
    }
    function setMode(mode,adjust=true){
      pause();S.mode=mode;
      container.querySelectorAll('[data-layer]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.layer===mode));
      el('confidence').hidden=mode!=='detector';
      el('videoSeek').min=mode==='flow'?109:0;
      el('videoSeek').max=mode==='flow'?133:209;
      if(!adjust)return;
      if(mode==='marks'&&!marksFor(S.frame,'car'))return seek(133);
      if(mode==='flow'&&(S.frame<109||S.frame>133))return seek(109);
      if(S.ready)overlay(S.frame);
    }
    function reveal(answer){
      S.open=true;S.answer=answer;
      el('multi').classList.remove('quiz');
      el('ask').hidden=true;
      el('answer').textContent=answer?'Your count was '+answer+'. ':'';
      el('discovery').hidden=false;
      el('fullControls').hidden=false;
      el('reviewSpace').hidden=false;
      setMode('marks',false);selectView('car');manual(133);
    }
    function pair(){
      const scene=v=>'<button id="'+v+'View" data-view="'+v+'" class="viewCell '+(v===S.selected?'bigView':'')+'" aria-label="Enlarge '+labels[v]+' camera" aria-pressed="'+(v===S.selected)+'">'+
        '<video id="'+v+'Video" muted playsinline preload="none" src="sightline/study/'+v+'.mp4"></video>'+
        '<img class="fixedView" id="'+v+'Still" alt="" hidden>'+
        '<svg class="marks" id="'+v+'Draw" viewBox="0 0 960 540" aria-hidden="true"></svg><span class="lens">'+html('camera')+labels[v]+'</span><span class="num" id="'+v+'Tag"></span></button>';
      container.innerHTML='<div class="sourceBar"><b>Murcia, Spain</b> <span>Staged crossing · No crash · 15 frames/s</span></div>'+
        '<div class="pairGrid '+(S.open?'':'quiz')+'" id="multi">'+views.map(scene).join('')+
        '<div id="ask" '+(S.open?'hidden':'')+'><span class="kicker">One frame · Car camera</span><h2>How many people are crossing?</h2>'+
        '<p>Count the group on the stripes. You can check your answer from two other angles.</p>'+
        '<div class="guesses">'+['≤5','6','7','8+'].map(a=>'<button data-guess="'+a+'">'+a+'</button>').join('')+'</div>'+
        '<button class="primary" id="skip">Reveal all three views '+html('next')+'</button></div></div>'+
        '<p class="error" id="mediaError" hidden>The recording could not be loaded. Open the complete offline folder in Chrome or Safari, then retry.</p>'+
        '<div id="fullControls" '+(S.open?'':'hidden')+'><div class="transport movieBar">'+
          '<button id="moviePlay" class="round" aria-label="Play aligned clips">'+html('play')+'</button>'+
          '<button id="framePrev" aria-label="Previous frame">−1</button><button id="frameNext" aria-label="Next frame">+1</button>'+
          '<span id="videoTime" class="clock"></span><div class="seek"><div class="track"><div class="played"></div></div><input id="videoSeek" type="range" min="0" max="209" value="133" aria-label="Paired preview frame"></div><span id="frameId"></span></div>'+
        '<div class="tools"><div class="segment" role="group" aria-label="Video overlay">'+
          [['raw','Original'],['marks','Review marks'],['detector','Detector'],['flow','Flow tracks']].map(([id,v])=>'<button data-layer="'+id+'">'+v+'</button>').join('')+'</div>'+
          '<div id="confidence" hidden>'+options()+'</div>'+
          '<div class="jump"><span>Inspect frame</span>'+[109,121,133].map(t=>'<button data-frame="'+t+'">'+t+'</button>').join('')+'</div></div>'+
        '<p id="sceneRead" role="status"></p></div>'+
        '<div id="discovery" '+(S.open?'':'hidden')+'><div class="finding"><div><span class="kicker">Frame 133 · Seven walkers</span>'+
        '<h2>Right number, wrong people.</h2><p><span id="answer"></span>In the car image, seven detections cover only six members of the group. One detection outside the group makes the total look right. The drone separates all seven.</p></div>'+
        '<button class="primary" id="showProof">'+html('eye')+'Inspect the boxes</button></div></div>'+
        '<div id="reviewSpace" '+(S.open?'':'hidden')+'>'+reviewForm()+'</div>'+
        '<details class="sourceNotes"><summary>Alignment, recording and limitations '+html('chevron')+'</summary><div class="copy">'+
        '<p>These recordings come from one staged crossing at the University of Murcia. The car shows people overlapping one another. This is a control for camera and detector differences. It offers no evidence of a van yielding, driver attention or a collision.</p>'+
        '<p>We manually aligned the first crossing using the lead walker’s arm movement and checked footfalls and the second arm raise. Preview frame 0 is car 285, drone 547 and roadside 533 in the 15 fps conversions. The original files start at different times. Treat timing as approximate. Use the adjacent-frame buttons to inspect sensitivity.</p>'+
        '<p>Review marks are hand-placed project references in three frames. They represent the same seven walkers in each camera. A match pairs one mark to one box containing it. Small parts of a walker can remain visible behind someone else. The car image is cropped by the bottom of the camera. Timing alone cannot separate occlusion from field of view.</p>'+
        '<p><a href="https://zenodo.org/records/18375218">Multi-perspective Traffic Video Recording</a> · R. Sanchez-Iborra and colleagues · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Trimmed, resampled, muted and annotated. Complete credits are in the footer.</p></div></details>';
      container.querySelectorAll('[data-guess]').forEach(b=>b.onclick=()=>reveal(b.dataset.guess));
      container.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>{if(S.open)selectView(b.dataset.view);});
      container.querySelectorAll('[data-layer]').forEach(b=>b.onclick=()=>setMode(b.dataset.layer));
      container.querySelectorAll('[data-frame]').forEach(b=>b.onclick=()=>{if(S.mode==='raw')setMode('marks',false);manual(+b.dataset.frame);});
      el('skip').onclick=()=>reveal('');
      el('answer').textContent=S.answer?'Your count was '+S.answer+'. ':'';
      el('moviePlay').onclick=toggleVideo;
      el('framePrev').onclick=()=>manual(S.frame-1);
      el('frameNext').onclick=()=>manual(S.frame+1);
      el('videoSeek').oninput=e=>manual(+e.target.value);
      el('conf').onchange=e=>{S.threshold=+e.target.value;overlay(S.frame);};
      el('showProof').onclick=()=>{
        S.threshold=.5;el('conf').value='0.5';selectView('car');setMode('detector',false);
        manual(133);el('multi').scrollIntoView({block:'center'});
      };
      bindForm();setMode(S.mode,false);seek(S.frame);
    }

    function localFrame(n){
      const group=groups[S.group],set=data.frames.filter(group.match);
      const found=set.find(item=>item.index===n);
      if(!found)throw Error('Unrecognized frame');
      S.local=found;
      const i=set.indexOf(found);
      el('caseTitle').textContent=group.title;
      el('caseStory').textContent=group.story;
      el('caseName').textContent='Chennai · '+found.area+' campus · f'+found.index;
      el('localImage').alt='Chennai camera still '+found.index;
      el('localImage').src='sightline/study/'+found.key+'.jpg';
      const detections=found.boxes.filter(a=>a[4]>=S.threshold);
      el('stillLayer').innerHTML=(S.source?found.labels.map(b=>box(b,colour.source,false)).join(''):'')+
         (S.detector?detections.map(b=>box(b,colour.model,true)).join(''):'');
      el('sourceLabel').textContent='Source · '+found.labels.length;
      el('modelLabel').textContent='Detector · '+detections.length;
      el('previousStill').disabled=i===0;el('nextStill').disabled=i===set.length-1;
      el('stills').innerHTML=set.map(item=>'<button data-still="'+item.index+'" aria-pressed="'+(n===item.index)+'">'+item.index+'</button>').join('');
      for(const b of container.querySelectorAll('[data-still]'))b.onclick=()=>localFrame(+b.dataset.still);
      el('previousStill').onclick=()=>localFrame(set[i-1].index);
      el('nextStill').onclick=()=>localFrame(set[i+1].index);
      container.querySelectorAll('[data-case]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.case===S.group));
      setForm();
    }
    function local(){
      container.innerHTML='<div class="sourceBar"><b>Chennai, India</b><span>Selected stills · No reliable timebase · IIT Madras</span></div>'+
      '<div class="localGrid"><div class="stillScreen"><div class="stillPhoto"><img id="localImage" alt="">'+
        '<svg class="marks" id="stillLayer" viewBox="0 0 960 600" aria-hidden="true"></svg><span id="caseName" class="lens"></span></div>'+
        '<div class="stillStrip"><button id="previousStill" aria-label="Previous still">‹</button><div id="stills"></div><button id="nextStill" aria-label="Next still">›</button></div></div>'+
        '<aside class="caseSelector"><span class="kicker">Review cases</span><div class="caseList">'+Object.entries(groups).map(([k,g],i)=>'<button data-case="'+k+'"><b>0'+(i+1)+'</b>'+g.label+html('next')+'</button>').join('')+
        '</div><h2 id="caseTitle"></h2><p id="caseStory"></p>'+
        '<div class="switches"><label><input id="sourceShow" type="checkbox" '+(S.source?'checked':'')+'><i></i><span id="sourceLabel"></span></label>'+
        '<label><input id="detectorShow" type="checkbox" '+(S.detector?'checked':'')+'><i></i><span id="modelLabel"></span></label></div>'+options()+'</aside></div>'+
        '<p class="underNote">Source boxes are class 4 in the dataset. The detector runs on the whole image. Its scores describe a person detection and do not indicate that someone is crossing.</p>'+
        reviewForm()+'<p class="source"><a href="https://zenodo.org/records/21545806">Chennai Traffic Dataset</a> · Muni Srinivasulu B, Bijo Sebastian, Lelitha Vanajakshi, IIT Madras · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Images resized and recompressed. Review and model overlays added here.</p>';
      for(const b of container.querySelectorAll('[data-case]'))b.onclick=()=>{
        S.group=b.dataset.case;localFrame(groups[S.group].start);
      };
      el('sourceShow').onchange=e=>{S.source=e.target.checked;localFrame(S.local.index);};
      el('detectorShow').onchange=e=>{S.detector=e.target.checked;localFrame(S.local.index);};
      el('conf').onchange=e=>{S.threshold=+e.target.value;localFrame(S.local.index);};
      const saved=S.local||data.frames.find(item=>groups[S.group].match(item)&&item.index===groups[S.group].start);
      localFrame(saved.index);bindForm();
    }

    function bench(){
      const a=data.fixed.fp32['0.5'],b=data.fixed.amp['0.5'],m=data.manifest,d=data.checks[418];
      const result=(text,o)=>'<tr><th scope="row">'+text+'</th><td>'+f(o.p50,2)+' ms</td><td>'+f(o.p95,2)+' ms</td><td>'+f(o.peak)+' MiB</td><td>'+o.matches+' / '+o.marks+'</td><td>'+f(o.precision)+'%</td><td>'+f(o.recall)+'%</td></tr>';
      const rows=Object.entries(data.fixed.fp32).map(([t,o])=>'<tr><th scope="row">'+f(t,2)+'</th><td>'+o.detections+'</td><td>'+o.matches+'</td><td>'+f(o.precision)+'%</td><td>'+f(o.recall)+'%</td></tr>').join('');
      container.innerHTML='<div class="sourceBar"><b>Colab · '+escape(m.hardware)+'</b><span>Faster R-CNN · ResNet-50 FPN v2 · COCO V1 · batch 1</span></div>'+
        '<div class="statStory"><div class="fraction"><span class="kicker">Median inference speedup</span><div class="big">'+f(a.p50/b.p50,2)+'×</div>'+
        '<p>Mixed precision reduced median inference from '+f(a.p50,2)+' to '+f(b.p50,2)+' ms on this GPU. Both runs matched '+a.matches+' of '+a.marks+' source marks.</p></div>'+
        '<div class="why"><h2>Why 91.8% needs context</h2><p>At a 0.50 score threshold, '+a.matches+' full-precision predictions matched a class-4 box. Another <b>'+(a.detections-a.matches)+' predictions had no match</b>. That is '+f(a.precision)+'% precision against the available labels.</p>'+
        '<p>Source labels include riders and at least one printed figure. Some distant people may be unlabelled. These numbers measure agreement with the annotations. They cannot tell us the percentage of hidden pedestrians found.</p>'+
        '<button class="inline" id="seeCase">Review the billboard example '+html('next')+'</button></div></div>'+
        '<article class="longread"><h2>Same frames, two precision modes</h2><p>100 evenly spaced frames per sequence, 200 total. '+a.empty+' have empty label files. The other '+(data.frames.filter(x=>!x.sample).length)+' selected stills outside the sample and the 630 Murcia camera frames are excluded from this table.</p>'+
        '<div class="hscroll" tabindex="0"><table><thead><tr><th>Run</th><th>Median</th><th>p95</th><th>Peak GPU</th><th>Matches</th><th>Precision</th><th>Recall</th></tr></thead><tbody>'+
        result('FP32',a)+result('AMP · FP16',b)+'</tbody></table></div>'+
        '<p class="source">Each frame ran once per mode in alternating order. Six warm-ups per mode and input shape. Timings cover synchronized inference on GPU-resident input, including model transforms and postprocessing. They exclude file decoding, transfer, display and tracking. Memory is the maximum allocated by PyTorch during a forward pass, excluding unused reserved memory.</p>'+
        '<h2 class="newBlock">Confidence changes the answer</h2><p>One-to-one matching in descending score order, requiring intersection over union of at least 0.50. All results below are FP32. No confidence threshold was fitted on this sample.</p>'+
        '<div class="hscroll" tabindex="0"><table><thead><tr><th>Score ≥</th><th>Boxes</th><th>Matches</th><th>Precision</th><th>Recall</th></tr></thead><tbody>'+rows+'</tbody></table></div>'+
        '<p>Label recall was '+f(data.group.on.recall)+'% on campus and '+f(data.group.off.recall)+'% off campus. Those subsets differ in scene content as well as lighting. This is one pilot on annotated training images, with repeated appearances of the same people.</p>'+
        '<h2 class="newBlock">A separate test of the same seven walkers</h2><p>We marked seven people at frame 109 in each view. A sparse Lucas–Kanade tracker propagates those points without seeing the independent checks at 121 and 133. If fewer than four local points pass a forward–backward consistency check and agree on motion, the track ends.</p>'+
        '<div class="hscroll" tabindex="0"><table><thead><tr><th>View at 133</th><th>Person boxes</th><th>Group marks<br>matched</th><th>Tracks<br>remaining</th><th>Median error<br>on survivors</th></tr></thead><tbody>'+
        views.map(v=>{
          const e=d[v].errors.filter(x=>x!==null).sort((x,y)=>x-y),mid=Math.floor(e.length/2);
          const med=e.length%2?e[mid]:(e[mid-1]+e[mid])/2;
          return '<tr><th scope="row">'+labels[v]+'</th><td>'+d[v].count+'</td><td>'+d[v].matched.length+' / 7</td><td>'+e.length+' / 7</td><td>'+f(med)+' px</td></tr>';
        }).join('')+'</tbody></table></div>'+
        '<p class="source">The count covers the entire image at score 0.50. Each review point can match only one detection containing it. The tracker is independent. Pixel errors measure distance to manually placed marks. Surviving tracks can drift. Track counts use all seven original seeds as the denominator. The cameras have different scales. This small example cannot establish general accuracy.</p>'+
        '<button class="inline" id="seeFlow">Watch the tracks '+html('next')+'</button>'+
        '<h2 class="newBlock">Recheck the experiment</h2><p>All 850 images were run in both modes on '+escape(m.hardware)+'. The review file includes raw boxes with scores from 0.15, label geometry, timing, input hashes, tracking results, reference marks and the sampling manifest.</p>'+
        '<div class="downloads"><a class="minor" download href="sightline/study/timings.csv">'+html('export')+'Timing CSV</a><a class="minor" download href="sightline/study/trial.json">'+html('export')+'Full trial JSON</a></div>'+
        '<p class="source">PyTorch '+escape(m.torch)+' · torchvision '+escape(m.torchvision)+' · CUDA '+escape(m.cuda)+' · OpenCV '+escape(m.opencv)+' · Python '+escape(m.python)+'<br>Input SHA-256 <code>'+escape(m.input)+'</code></p></article>';
      el('seeCase').onclick=()=>{S.local=null;S.group='poster';S.source=true;show('local');localFrame(2648);};
      el('seeFlow').onclick=()=>{S.open=true;S.mode='flow';S.frame=109;S.selected='car';show('pair');};
    }
    function show(study=S.study){
      pause();seekId++;S.ready=false;S.study=study;
      document.querySelectorAll('[data-study]').forEach(b=>b.setAttribute('aria-pressed',study===b.dataset.study));
      if(study==='pair')pair();else if(study==='local')local();else bench();
      window.scrollTo(0,0);
    }
    document.querySelectorAll('[data-study]').forEach(b=>b.onclick=()=>show(b.dataset.study));
    return {show,pause};
  };
})(globalThis);
