(function(root) {
  'use strict';
  const W=1080,H=1350;
  const G=root.SightlineGeometry,trial=root.SightlineData;
  const canvas=(w,h)=>Object.assign(document.createElement('canvas'),{width:w,height:h});
  const master=canvas(W,H),c=master.getContext('2d',{alpha:false});
  const street=canvas(W,574),eye=canvas(W,510),move=canvas(W,836);
  const ink='#10343c',dark='#0a272e',snow='#f8f8f0',mint='#51e0b9',amber='#ffbb3b',
        soft='#b3c9c9',gray='#4c676b',green='#00766b';
  const linear=(t,a,b)=>G.clamp((t-a)/(b-a),0,1);
  const step=(t,a,b)=>{const k=linear(t,a,b);return k*k*(3-2*k);};
  const mix=(a,b,t)=>a+(b-a)*t;
  const t2=t=>t.toFixed(2);
  let renderer;
  const images=new Map();
  function block(x,y,w,h,col,r=0){
    c.beginPath();c.roundRect(x,y,w,h,r);c.fillStyle=col;c.fill();
  }
  function line(x,y,x1,y1,col,width=2,dash=[]){
    c.save();c.strokeStyle=col;c.lineWidth=width;c.setLineDash(dash);
    c.beginPath();c.moveTo(x,y);c.lineTo(x1,y1);c.stroke();c.restore();
  }
  function dot(x,y,r,col,stroke='',lw=1){
    c.beginPath();c.arc(x,y,r,0,2*Math.PI);c.fillStyle=col;c.fill();
    if(stroke){c.strokeStyle=stroke;c.lineWidth=lw;c.stroke();}
  }
  function text(s,x,y,size,color,weight=600,align='left',display=false,tracking=0,max=0){
    c.save();
    c.font=weight+' '+size+'px '+(display?'Bricolage':'"DM Sans"')+',sans-serif';
    c.textAlign=align;c.textBaseline='alphabetic';c.letterSpacing=tracking+'px';
    c.fillStyle=color;
    const measured=c.measureText(s).width;
    if(max>0&&measured>max)c.fillText(s,x,y,max);else c.fillText(s,x,y);
    c.restore();
    return measured;
  }
  function title(t,first,second,light=false,y=200,size=85){
    const col=light?ink:snow,tone=light?green:mint;
    text(first,54,y+(1-step(t,0,.32))*18,size,col,735,'left',true,-3.35,970);
    if(second)text(second,54,y+size*1.03+(1-step(t,.04,.43))*18,size,tone,735,'left',true,-3.35,970);
  }
  function chip(label,x,y,bg='#0e303bee',fg=snow,size=24){
    const measure=(s)=>{c.save();c.font='680 '+size+'px "DM Sans",sans-serif';const sw=c.measureText(s).width;c.restore();return sw;};
    block(x,y,measure(label)+38,size+23,bg,11);
    text(label,x+19,y+size+2,size,fg,680);
  }
  function logo(x,y,scale,tone){
    c.save();c.translate(x,y);c.scale(scale,scale);
    c.transform(1,0,-.36,1,0,0);
    for(let j=0;j<5;j++)block(j*12,0,8,30,j===4?amber:tone,1.3);
    c.restore();
  }
  function base(time,label,light=false){
    const fg=light?ink:snow,muted=light?gray:soft;
    block(0,0,W,H,light?snow:dark);
    logo(68,57,.89,light?green:mint);text('Sightline',135,83,38,fg,730,'left',true,-1.2);
    text(label,1025,79,23,muted,720,'right',false,2,664);
    line(55,111,1025,111,light?'#cedbd6':'#375056',2);
    block(0,H-8,W,8,light?'#d9dfda':'#334951');
    block(0,H-8,W*time/40,8,light?green:mint);
  }
  function crop(img,rect,x,y,w,h,r=0){
    if(!img)throw Error('Missing camera frame');
    c.save();c.beginPath();c.roundRect(x,y,w,h,r);c.clip();
    const [sx,sy,sw,sh]=rect;
    c.drawImage(img,sx,sy,sw,sh,x,y,w,h);
    c.restore();
    return (a,b)=>[x+(a-sx)*w/sw,y+(b-sy)*h/sh];
  }
  function pane(img,x,y,w,h,r=18){
    return crop(img,[0,0,img.width,img.height],x,y,w,h,r);
  }
  function outline(x,y,w,h,color,lineWidth){
    c.lineWidth=lineWidth;c.strokeStyle=color;c.beginPath();c.roundRect(x,y,w,h,3);c.stroke();
  }
  function source(textValue,light=false){
    text(textValue,54,1294,24,light?gray:soft,560,'left',false,.08,974);
  }
  function numbered(pt,id,dx,dy){
    const [x,y]=pt,col=id===5||id===6?amber:mint;
    line(x,y,x+dx,y+dy,ink,6);line(x,y,x+dx,y+dy,col,3);
    dot(x,y,6,col,ink,2);
    dot(x+dx,y+dy,20,col,ink,2.4);
    text(String(id),x+dx,y+dy+8,23,ink,780,'center');
  }
  function carFrame(t){
    return Math.min(133,84+Math.floor(t*15));
  }
  function open(t){
    base(t,'01    /    CAR CAMERA');
    title(t,'How many people','are crossing?');
    const n=carFrame(t);
    const zoom=step(t,0,3.35);
    const sw=mix(756,732,zoom),sh=sw*.704;
    const sx=mix(180,45,zoom);
    crop(images.get('car'+n),[sx,540-sh,sw,sh],0,348,W,760);
    chip('Recorded · Murcia, Spain',52,386);
    block(55,1159,962,5,'#355459',3);
    block(55,1159,962*linear(t,0,3.28),5,amber,3);
    dot(55+962*linear(t,0,3.28),1161,10,amber);
    text('Count only the group on the stripes.',54,1238,39,snow,665,'left',false,-.9);
    source('Staged crossing  /  15 fps  /  No crash');
  }
  function boxes(t){
    const u=t-3.5;
    base(t,'01    /    DETECTOR');
    title(u,'Seven boxes.','One walker missed.');
    const img=images.get('car133');
    const plot=crop(img,[51,157,743,383],0,346,1080,557);
    const det=trial.clips.car.boxes[133].filter(b=>b[4]>=.50).sort((a,b)=>a[0]-b[0]);
    const extra=det.find(b=>b[2]-b[0]<19);
    if(det.length!==7||!extra)throw Error('Camera result changed');
    det.forEach((b,j)=>{
      const e=step(u,.05+j*.058,.25+j*.058);
      if(e<=0)return;
      const [l,top]=plot(...b),[r,bottom]=plot(b[2],b[3]),wrong=b===extra;
      const col=wrong?amber:mint;
      c.save();c.globalAlpha=e;
      outline(l,top,r-l,bottom-top,col,3.7);
      if(wrong)dot((l+r)*.5,(top+bottom)*.5,35,'#ffffff00',col,3.5);
      c.restore();
    });
    chip('Frozen frame 133',52,384);
    const e=step(u,.43,.86);
    c.save();c.globalAlpha=e;
    crop(img,[178,400,93,58],54,965,238,148,12);
    outline(54+(extra[0]-178)/93*238,965+(extra[1]-400)/58*148,
      (extra[2]-extra[0])/93*238,(extra[3]-extra[1])/58*148,amber,3);
    text('One box is in the background.',332,1014,41,amber,700,'left',true,-1.1,690);
    text('Only six match the group.',332,1069,39,snow,640,'left',false,-.85);
    c.restore();
    text('Look at the pair on the right.',54,1222,43,snow,650,'left',false,-1.0);
    source('Faster R-CNN  /  FP32  /  score ≥ 0.50');
  }
  function split(t){
    const u=t-7.5;
    base(t,'01    /    TWO ANGLES');
    title(u,'Seven walkers.','Same moment.',false,197,75);
    const n=109+Math.floor(24*linear(u,0,1.7)+.000001);
    const plot=crop(images.get('car'+n),[75,211,770,329],0,309,1080,462);
    const air=crop(images.get('drone'+n),[180,44,745,496],133,781,813,541,14);
    chip('Car',45,344);
    chip('Drone',46,802,'#16424a');
    const e=step(u,1.65,1.96);
    if(e>0){
      c.save();c.globalAlpha=e;
      for(const [id,offset] of [[5,[43,-72]],[6,[-47,-100]]]){
        numbered(plot(...trial.checks[418].car.marks[id-1]),id,...offset);
      }
      const shift=[[55,0],[-47,-22],[-33,34],[58,0],[-60,-3],[54,12],[-54,20]];
      trial.checks[418].drone.marks.forEach((p,i)=>numbered(air(...p),i+1,...shift[i]));
      c.restore();
    }
    c.save();c.translate(65,1290);c.rotate(-Math.PI/2);
    text('APPROX. SYNC',0,0,21,soft,700,'left',false,2.8);
    c.restore();
  }
  function streetRise(t){
    const u=t-11.5;
    base(t,'02    /    SIMULATION',true);
    title(u,'What if a van','blocked the view?',true);
    const amount=step(u,1.48,4.10);
    const state=G.scene(1.4*linear(u,0,1.4),2);
    renderer.draw(move,state,{lift:amount,yaw:-.43,pitch:.81,carFov:32,span:31.5,guides:true});
    pane(move,0,342,W,836,0);
    chip(amount<.12?'Adjacent lane':'Chennai-inspired street',50,379);
    text(amount<.35?'The van yields at an unsignalised crossing.':'One lane stops. The other keeps moving.',
       54,1243,39,ink,690,'left',true,-1.05,970);
    source('Simulated street  /  pedestrian 1.4 m/s  /  car 7 m/s',true);
  }
  function streetCompare(t){
    const u=t-16.5;
    base(t,'02    /    SIMULATION');
    text('Freeze the walk. Move the van.',54,201,73,snow,720,'left',true,-3,978);
    const gap=2+step(u,.95,3.90)*8;
    const state=G.scene(1.4,gap);
    const plot=renderer.draw(street,state,{span:31.4});
    renderer.draw(eye,state,{angle:'eye'});
    const unm=renderer.measure(state).fraction;
    pane(street,0,247,W,574,0);
    crop(eye,[0,33,W,415],0,828,W,415);
    chip('Same instant  ·  1.40 s',42,283);
    chip('Van at '+gap.toFixed(1)+' m',812,283,amber,ink);
    chip(unm===0?'Hidden':unm===1?'Fully visible':'Partly visible',42,860,unm===1?mint:amber,ink);
    if(!plot.walker)throw Error('Missing street projection');
    text('Van front to crossing centre',52,1306,28,soft,550);
    text(Math.round(unm*100)+'% of silhouette in view',1027,1306,28,mint,690,'right');
  }

  function comparison(t){
    const u=t-22;
    const cmp=G.compare(10);
    base(t,'02    /    SIMULATION',true);
    text(t2(cmp.earlier)+' seconds',52,272,137,green,750,'left',true,-6,980);
    text('earlier line of sight',57,361,83,ink,700,'left',true,-3,960);
    const st=G.scene(1.4,10);
    renderer.draw(eye,st,{angle:'eye'});
    pane(eye,0,415,W,510,0);
    const e=step(u,.12,.82);
    for(const [i,d] of [[0,cmp.baseline],[1,cmp.current]]){
      const y=1004+i*80,l=211,r=843,a=l+(r-l)*d/2.5;
      text((i===0?'2':'10')+' m',55,y+12,38,ink,685);
      block(l,y-13,r-l,26,'#bce4d8',6);block(l,y-13,(a-l)*e,26,amber,6);
      text(t2(d)+' s',1022,y+12,39,ink,710,'right',true,-.5);
    }
    text('Time until the line to the torso clears.',55,1208,39,ink,650,'left',false,-.55);
    source('Modelled geometry only. Reaction and braking were not measured.',true);
  }
  function redTest(t){
    const u=t-26;
    base(t,'03    /    RED LIGHT TEST');
    title(u,'Both lanes stop.','No moving encounter.',false,200,80);
    const state=G.scene(2.5*linear(u,.1,3.58),2,'red');
    renderer.draw(street,state,{yaw:-.46,pitch:.74,span:22.9});
    renderer.draw(eye,state,{angle:'eye'});
    pane(street,0,341,W,574,0);
    crop(eye,[0,0,W,416],0,924,1080,416);
    chip('Stationary  ·  0 km/h',42,378);
    chip('Simulation',42,1243);
    chip('Both vehicles stopped',725,1243,mint,ink);
  }
  function figures(t){
    const u=t-30;
    base(t,'04    /    CHENNAI, 2024');
    text('186',47,337,222,amber,750,'left',true,-10);
    text('of 542',429,331,102,snow,690,'left',true,-4);
    text('people killed on Chennai roads',55,439,61,snow,670,'left',true,-1.9,970);
    text('were pedestrians.',55,510,61,snow,670,'left',true,-1.9);
    for(let i=0;i<542;i++){
      const x=69+i%31*31.36,y=588+Math.floor(i/31)*24.4;
      const phase=step(u,.04+i*.0015,.32+i*.0015);
      dot(x,y,phase*(i<186?8.65:7.3),i<186?amber:'#44616a');
    }
    text('How many were hidden from view?',54,1105,50,snow,680,'left',true,-1.75,968);
    text('The published totals don’t say.',54,1170,45,mint,630,'left',false,-1.25);
    source('MoRTH  ·  Road Accidents in India 2024  ·  Annexure 46');
  }
  function closing(t){
    const u=t-35;
    base(t,'AETHER    /    BY HARI',true);
    title(u,'Which crossing','would you test?',true,228,104);
    const state=G.scene(1.47,6,'bike');
    renderer.draw(street,state,{yaw:mix(-.46,-.19,step(u,0,5)),pitch:.88,span:28.8});
    pane(street,0,401,W,574,0);
    chip('Simulated two-wheeler',46,438);
    text('Sightline',54,1073,77,ink,765,'left',true,-3);
    text('A crossing visibility study',1022,1069,34,green,660,'right',false,-.75);
    line(54,1115,1026,1115,'#c0ccc7');
    text('Recorded video · Multi-perspective Traffic Video Recording',54,1168,28,ink,610,'left',false,0,970);
    text('R. Sanchez-Iborra et al. · doi.org/10.5281/zenodo.18375218',54,1211,27,gray,570,'left',false,0,970);
    text('Cropped, aligned and annotated · CC BY 4.0',54,1253,27,gray,560);
    text('creativecommons.org/licenses/by/4.0/',54,1294,25,gray,560);
  }
  async function init(){
    await Promise.all([document.fonts.load('740 60px Bricolage'),document.fonts.load('600 40px "DM Sans"')]);
    renderer=root.SightlineRenderer();
    if(renderer.kind!=='webgl')throw Error('This export requires WebGL 2');
    return renderer.kind;
  }
  async function add(name,url){
    const img=new Image();img.src=url;await img.decode();
    if(!img.naturalWidth)throw Error('Missing source frame '+name);
    images.set(name,img);
  }
  function render(t,quality=.948){
    c.save();
    if(t<3.5)open(t);else if(t<7.5)boxes(t);else if(t<11.5)split(t);
    else if(t<16.5)streetRise(t);else if(t<22)streetCompare(t);else if(t<26)comparison(t);
    else if(t<30)redTest(t);else if(t<35)figures(t);else closing(t);
    c.restore();
    return master.toDataURL('image/jpeg',quality).split(',')[1];
  }
  root.SightlineFilm={render,init,add};
})(globalThis);
