(function(root){
  'use strict';
  const G = root.SightlineGeometry;
  const lerp=(x,y,f)=>x+(y-x)*f;
  const ease=f=>f*f*(3-2*f);

  function polygon(ctx,points,fill){
    if(!points.length)return;
    ctx.beginPath();points.forEach(p=>ctx.lineTo(...p));ctx.closePath();
    ctx.fillStyle=fill;ctx.fill();
  }
  function cue(ctx,x,y,r,text,fill){
    ctx.save();
    ctx.fillStyle=fill;ctx.strokeStyle='#fff';ctx.lineWidth=2;
    ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);ctx.fill();ctx.stroke();
    if(text){
      ctx.font='bold '+Math.round(r*1.24)+'px "DM Sans", sans-serif';
      ctx.textBaseline='middle';ctx.textAlign='center';ctx.fillStyle='white';ctx.fillText(text,x,y+.05*r);
    }
    ctx.restore();
  }
  function dash(c,p,q,width,color,dashes=[]){
    c.save();c.beginPath();c.moveTo(...p);c.lineTo(...q);c.setLineDash(dashes);
    c.strokeStyle=color;c.lineWidth=width;c.lineCap='round';c.stroke();c.restore();
  }

  function map(ctx,s,w,h) {
    ctx.fillStyle='#e4e2d5';ctx.fillRect(0,0,w,h);
    const scale=Math.min(w/38,h/11),left=w/2+12.5*scale,top=h/2-3.5*scale;
    const point=([x,z])=>[left+x*scale,top+z*scale];
    function rect(x,z,b,d,c,r=0){
      ctx.fillStyle=c;ctx.beginPath();ctx.roundRect(...point([x,z]),b*scale,d*scale,r*scale);ctx.fill();
    }
    rect(-70,0,160,7,'#516571');
    for(let i=-10;i<9;i++)if(i)rect(i*4-.97,3.46,1.94,.08,'#edece3');
    for(let i=0;i<10;i++)rect(-1.45,.25+.677*i,2.9,.4,'#fff');
    polygon(ctx,G.region(s).map(point),'#fd8c4966');
    const p=point([s.x,s.eye[2]]),q=point([0,s.z]);
    dash(ctx,p,q,2.4,s.hidden?'#ff8a43':'#1aedc2',s.hidden?[6,5]:[]);
    rect(-s.gap-4.8,.65,4.8,2.2,'#ffb834',.18);
    rect(-s.gap-1,.77,.55,1.95,'#243943',.1);
    if(s.mode==='bike')rect(s.x-.86,s.eye[2]-.26,1.72,.52,'#1197ef',.19);
    else{
      rect(s.x-2.49,s.eye[2]-.95,4.39,1.9,'#118bed',.29);
      rect(s.x+.34,s.eye[2]-.83,.7,1.66,'#1a3d57',.11);
    }
    cue(ctx,...q,Math.max(5,.28*scale),'','#e03521');
    return {drag:[...point([-s.gap-2.4,1.75]),-scale,scale*5,scale*2.5]};
  }

  function diagramOnly(){
    return {kind:'diagram',draw(canvas,s,options={}){
      const c=canvas.getContext('2d'),w=canvas.width,h=canvas.height;
      if(options.angle==='eye'){
        c.fillStyle='#16353c';c.fillRect(0,0,w,h);
        c.fillStyle='#fff';c.font='600 '+Math.round(w*.045)+'px "DM Sans",sans-serif';c.textAlign='center';
        c.fillText(s.hidden?'Torso ray blocked':'Torso ray clear',w/2,h*.52);
      }else map(c,s,w,h);
    }};
  }
  function makeRenderer(){
    const T=root.THREE;
    if(!T)return diagramOnly();
    const glcanvas=document.createElement('canvas');
    const gl=glcanvas.getContext('webgl2',{alpha:false,antialias:true,preserveDrawingBuffer:true});
    if(!gl)return diagramOnly();
    const renderer=new T.WebGLRenderer({canvas:glcanvas,context:gl,antialias:true,alpha:false,preserveDrawingBuffer:true});
    renderer.shadowMap.enabled=true;renderer.shadowMap.type=T.PCFShadowMap;
    renderer.shadowMap.autoUpdate=false;
    renderer.setScissorTest(true);renderer.setSize(1250,810,false);
    const world=root.SightlineStreet(T),actors=root.SightlineActors(T,world);
    const camera=new T.PerspectiveCamera(35,1,.068,118);
    const {scene,v}=world;
    const band=new T.BufferGeometry();
    const positions=new T.Float32BufferAttribute(new Float32Array(36),3);
    band.setAttribute('position',positions);
    const shade=new T.Mesh(band,new T.MeshBasicMaterial({color:0xff862b,depthWrite:false,
      side:T.DoubleSide,transparent:true,opacity:.46}));
    shade.frustumCulled=false;
    scene.add(shade);
    let lastKey='';
    function project(x,y,z,w,h) {
      const p=v(x,y,z).project(camera);
      return [w*(p.x+1)/2,h*(1-p.y)/2];
    }
    function transformShade(s){
      const region=G.region(s);
      let n=0;
      for(let i=1;i<region.length-1;i++){
        for(const p of [region[0],region[i],region[i+1]])positions.setXYZ(n++,p[0],.027,p[1]);
      }
      positions.needsUpdate=true;band.setDrawRange(0,n);
    }
    const mask=root.SightlineMask(T,renderer,scene,actors);
    function update(s) {
      const key=s.mode+'/'+s.t+'/'+s.gap+'/'+s.box[0][2];
      if(key===lastKey)return false;
      actors.update(s);transformShade(s);lastKey=key;
      renderer.shadowMap.needsUpdate=true;
      return true;
    }
    function measure(s){update(s);return mask(s);}
    function draw(canvas,s,opts={}){
      const c=canvas.getContext('2d'),w=canvas.width,h=canvas.height,aspect=w/h;
      if(opts.angle==='map')return map(c,s,w,h);
      const factor=opts.lift??(opts.angle==='eye'?0:1);
      const driver=factor<.0001,sceneView=factor>.999;
      const change=update(s);
      const pv=G.modes[s.mode];
      const u=ease(factor);
      const eye=v(...s.eye);
      const ctrX=Math.min(-4.9,s.x*.47);
      const viewSpan=opts.span??Math.max(22.9,-s.x+12);
      const aim=v(ctrX,.32,3.44);
      const sep=opts.yaw??-.332, elevation=opts.pitch??.794;
      const lens=opts.fov??31;
      const len=viewSpan/(2*Math.tan(lens*Math.PI/360)*Math.min(2.34,aspect));
      const oblique=v(Math.sin(sep)*Math.cos(elevation),Math.sin(elevation),Math.cos(sep)*Math.cos(elevation)).multiplyScalar(len).add(aim);
      const carLook=v(0,s.mode==='red'?1.64:1.06,3.44);
      const carV=opts.carFov??(s.mode==='red'?45:28);
      camera.fov=lerp(carV,lens,u);camera.aspect=aspect;
      camera.position.copy(eye).lerp(oblique,u);
      if(!driver&&!sceneView){
        camera.position.y+=Math.sin(u*Math.PI)*3.6;
        camera.position.x-=Math.sin(u*Math.PI)*1.6;
      }
      camera.lookAt(carLook.lerp(aim,u));camera.updateProjectionMatrix();camera.updateMatrixWorld();
      actors.car.visible=s.mode!=='bike' && factor>.16;
      actors.bike.visible=s.mode==='bike' && factor>.16;
      actors.person.visible=!opts.omitPerson;
      shade.visible=opts.guides!==false && factor>.66;
      shade.material.opacity=.49*G.clamp((factor-.66)*3.2,0,1);
      if(glcanvas.width<w || glcanvas.height<h)renderer.setSize(Math.max(w,glcanvas.width),Math.max(h,glcanvas.height),false);
      renderer.setViewport(0,0,w,h);renderer.setScissor(0,0,w,h);
      if(change || driver!==draw.wasDriver || draw.withWalker!==actors.person.visible)renderer.shadowMap.needsUpdate=true;
      draw.withWalker=actors.person.visible;
      draw.wasDriver=driver;
      renderer.render(scene,camera);
      c.drawImage(glcanvas,0,glcanvas.height-h,w,h,0,0,w,h);
      const pt=(x,y,z)=>project(x,y,z,w,h);
      if(driver){
        c.save();
        const vignette=c.createLinearGradient(0,h*.84,0,h);
        vignette.addColorStop(0,'#172d3900');vignette.addColorStop(1,'#1529368a');
        c.fillStyle=vignette;c.fillRect(0,h*.84,w,h*.16);
        if(s.mode!=='bike'){
          c.beginPath();c.moveTo(0,h);c.lineTo(0,h*.954);
          c.bezierCurveTo(.19*w,.911*h,.69*w,.921*h,w,.974*h);c.lineTo(w,h);c.fillStyle='#185d81';c.fill();
          c.beginPath();c.moveTo(0,h);c.lineTo(0,h*.966);
          c.quadraticCurveTo(.54*w,.917*h,w,.986*h);c.lineTo(w,h);c.fillStyle='#203948';c.fill();
        }
        c.restore();
      }
      if(opts.guides!==false && factor>.65){
        c.save();c.globalAlpha=G.clamp((factor-.65)*3.25,0,1);
        const a=pt(...s.eye),b=pt(...s.point);
        const scale=G.clamp(w/820,.72,2.68),ray=s.hidden?'#ffd584':'#31ffdd';
        if(s.hidden){
          const cutAt=u=>pt(lerp(s.x,0,u),lerp(pv.y,1.18,u),lerp(pv.z,s.z,u));
          dash(c,a,cutAt(s.cut[0]),4.4*scale,'#5c401a9c');
          dash(c,a,cutAt(s.cut[0]),2.14*scale,ray);
          dash(c,cutAt(s.cut[0]),b,2.38*scale,'#fff4d2',[6*scale,6*scale]);
          cue(c,...cutAt(s.cut[0]),5.4*scale,'','#ec6425');
        }else {
          dash(c,a,b,5*scale,'#13243666');dash(c,a,b,2.5*scale,ray);
        }
        cue(c,...a,4.6*scale,'','#1872be');
        const halo=pt(0,.06,s.z);
        c.lineWidth=2.25*scale;c.strokeStyle='#ffffff';
        c.beginPath();c.ellipse(halo[0],halo[1],12*scale,7.2*scale,0,0,Math.PI*2);c.stroke();
        const marker=pt(0,2.25,s.z);
        c.fillStyle='#d63824';c.lineWidth=1.55*scale;c.strokeStyle='#ffffff';
        c.beginPath();c.moveTo(marker[0]-6*scale,marker[1]-6*scale);c.lineTo(marker[0]+6*scale,marker[1]-6*scale);
        c.lineTo(marker[0],marker[1]+3*scale);c.closePath();c.fill();c.stroke();
        c.restore();
      }
      const grip=pt(-s.gap-2.4,1.35,1.75);
      const perMetre=pt(-s.gap-3.4,1.35,1.75)[0]-grip[0];
      return {walker:pt(...s.point),car:driver?null:pt(...s.eye),van:pt(...actors.van.position.toArray()),
        drag:[...grip,perMetre,Math.abs(perMetre*4.8),Math.abs(perMetre*2.85)]};
    }
    return {kind:'webgl',draw,measure,renderer};
  }
  root.SightlineRenderer=makeRenderer;
})(globalThis);
