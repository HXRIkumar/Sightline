/* A small Chennai streetscape. All dimensions in metres. */
(function (root) {
  'use strict';
  const G=root.SightlineGeometry;
  function createWorld(T) {
    const scene = new T.Scene();
    scene.background = new T.Color(0xc6e1eb);
    scene.fog = new T.Fog(0xd9e8e9,32,84);
    const road = new T.Group(), background = new T.Group();
    scene.add(road,background);
    const palette = { tire:0x172433, glass:0x24404f, rubber:0x142a33, wheel:0xdde3e2, amber:0xfba92d, blue:0x007bb8 };
    const mats=new Map();
    const cube=new T.BoxGeometry(1,1,1);
    const ball=new T.SphereGeometry(1,16,12);
    const rock=new T.DodecahedronGeometry(1,0);
    const roller=new T.CylinderGeometry(1,1,1,18);
    const v=(x,y,z)=>new T.Vector3(x,y,z);
    let seed = 48297;
    function random(){seed=(1664525*seed+1013904223)>>>0; return seed/4294967296;}
    function mat(color, flat = false) {
      if (typeof color==='object') return color;
      const key = String(color) + flat;
      if (!mats.has(key)) mats.set(key, new T.MeshLambertMaterial({color,flatShading:flat}));
      return mats.get(key);
    }
    function group(parent,x=0,y=0,z=0){
      const g=new T.Group(); g.position.set(x,y,z); parent.add(g);return g;
    }
    function mesh(g,geom,color,x,y,z,w=1,h=1,d=1) {
      const m=new T.Mesh(geom,mat(color));
      m.position.set(x,y,z);m.scale.set(w,h,d);
      m.castShadow=true;m.receiveShadow=true;g.add(m);return m;
    }
    function box(g,x,y,z,w,h,d,color,r=0) {
      if(!r)return mesh(g,cube,color,x,y,z,w,h,d);
      const geometry=new T.RoundedBoxGeometry(w,h,d,2,Math.min(r,w/2,h/2,d/2));
      return mesh(g,geometry,color,x,y,z);
    }
    const oval=(g,x,y,z,w,h,d,c)=>mesh(g,ball,c,x,y,z,w,h,d);
    const cyl=(g,x,y,z,r,h,c)=>mesh(g,roller,c,x,y,z,r,h,r);
    function rod(g,from,to,r,c) {
      const a=v(...from),b=v(...to),pos=a.clone().lerp(b,.5);
      const obj=cyl(g,pos.x,pos.y,pos.z,r,a.distanceTo(b),c);
      obj.quaternion.setFromUnitVectors(v(0,1,0),b.sub(a).normalize());
      return obj;
    }
    function label(g,x,y,z,w,h,rotation,str,bg,fg,font='DM Sans',weight=800) {
      const can=document.createElement('canvas');can.width=768;
      can.height=Math.max(64,Math.round(768*h/w));
      const c=can.getContext('2d');c.fillStyle=bg;c.fillRect(0,0,can.width,can.height);
      c.font=weight+' '+Math.round(can.height*.64)+'px "'+font+'",Arial,sans-serif';
      c.textAlign='center';c.textBaseline='middle';c.fillStyle=fg;
      c.fillText(str,can.width*.5,can.height*.53,can.width*.93);
      const tex=new T.CanvasTexture(can);tex.colorSpace=T.SRGBColorSpace;tex.anisotropy=4;
      const surface=new T.MeshBasicMaterial({map:tex});
      const m=mesh(g,new T.PlaneGeometry(w,h),surface,x,y,z);
      m.castShadow=false;m.rotation.y=rotation;return m;
    }
    function stains(g,x,z,w,d,opacity=.6){
      const c=document.createElement('canvas');c.width=c.height=96;
      const cx=c.getContext('2d'),gr=cx.createRadialGradient(48,48,2,48,48,48);
      gr.addColorStop(0,'rgba(18,24,27,.94)');gr.addColorStop(.55,'rgba(25,34,44,.83)');gr.addColorStop(1,'rgba(24,30,36,0)');
      cx.fillStyle=gr; cx.fillRect(0,0,96,96);
      const m=mesh(g,new T.PlaneGeometry(w,d),new T.MeshBasicMaterial({
        map:new T.CanvasTexture(c),transparent:true,depthWrite:false,opacity
      }),x,.019,z);m.rotation.x=-Math.PI/2;m.castShadow=false;
    }
    // Repeated architectural details share a draw call even on the animated vehicle bodies.
    function batch(g) {
      g.updateWorldMatrix(true,true);
      const buckets=new Map();
      g.traverse(o=>{
        if (!o.isMesh || o.isInstancedMesh || o.material.transparent) return;
        const id = o.geometry.uuid + '/' + o.material.uuid + o.castShadow;
        if(!buckets.has(id)) buckets.set(id,[]);
        buckets.get(id).push(o);
      });
      const inv=g.matrixWorld.clone().invert();
      for(const rows of buckets.values()){
        if(rows.length<2)continue;
        const sample=rows[0];
        const m=new T.InstancedMesh(sample.geometry,sample.material,rows.length);
        rows.forEach((o,i)=>m.setMatrixAt(i,new T.Matrix4().multiplyMatrices(inv,o.matrixWorld)));
        rows.forEach(o=>o.removeFromParent());
        m.castShadow=sample.castShadow;m.receiveShadow=true;
        m.computeBoundingSphere(); g.add(m);
      }
    }
    const sun=new T.DirectionalLight(0xffefcb,2.13);
    sun.position.set(3,18,15);sun.target.position.set(-8,0,2);
    sun.castShadow=true;
    Object.assign(sun.shadow.camera,{left:-21,right:21,top:16,bottom:-16,near:.5,far:62});
    sun.shadow.camera.updateProjectionMatrix();
    sun.shadow.mapSize.set(2048,2048);sun.shadow.bias=-.00022;sun.shadow.normalBias=.018;sun.shadow.radius=2.2;
    scene.add(sun,sun.target,new T.HemisphereLight(0xf2faff,0xffdfcc,1.87));
    const asphalt=document.createElement('canvas');asphalt.width=asphalt.height=768;
    const ground=asphalt.getContext('2d'),pixels=ground.createImageData(768,768);
    for(let i=0;i<pixels.data.length;i+=4){
      const k=Math.round((random()-.5)*16 + Math.sin(i*.00015)*1.3);
      pixels.data.set([82+k,98+k,109+k,255],i);
    }
    ground.putImageData(pixels,0,0);
    const grain=new T.CanvasTexture(asphalt);grain.colorSpace=T.SRGBColorSpace;
    grain.wrapS=grain.wrapT=T.RepeatWrapping;grain.repeat.set(11,1);
    const pavement=new T.MeshLambertMaterial({map:grain,color:0xffffff});
    const street=mesh(road,new T.PlaneGeometry(102,7),pavement,0,0,3.5);
    street.rotation.x=-Math.PI/2;street.castShadow=false;
    box(road,0,-.195,1,160,.24,75,0xcdd2c4);
    const paint=0xf8f6e5;
    function stripe(x,z,w,d,c=paint){
      const m=box(road,x,.006,z,w,.011,d,c);m.castShadow=false;
    }
    for(let i=-12;i<=12;i++) if(i)stripe(4.2*i,3.5,2.4,.092,0xf0f0dc);
    for(const z of [.16,6.84])stripe(0,z,94,.075);
    for(let i=0;i<10;i++) stripe(0,.46+i*.676,2.9,.396);
    for(const side of [-1,1]){
      const edge=side<0?0:7;
      box(road,0,.043,edge+side*3.08,104,.214,6,0xe4d8c6);
      for(let n=-57;n<58;n++){
        const x=n*.82;
        const dip=Math.abs(x)<1.65;
        box(road,x,dip?.028:.065,edge+side*.08,.818,dip?.056:.18,.16,dip?0xefc969:n%2?0xf8bd42:0x263742);
      }
      for(let n=-36;n<36;n++)box(road,n*1.14,.151,edge+side*1.71,.014,.004,3.18,0xc4b8a7);
      for(let n=0;n<52;n++)box(road,n*.8-20,.157,edge+side*.82,.789,.011,.31,0xf1b542);
      for(let n=0;n<8;n++){
        const x=n*9-28;
        box(road,x,.01,edge-side*.105,.48,.008,.15,0x24363a);
        for(let i=-3;i<4;i++)box(road,x+.062*i,.016,edge-side*.105,.019,.008,.155,0x69767a);
      }
    }
    function balcony(g,y,w) {
      box(g,0,y,1,w+.1,.16,2.2,0xf7ecd1);
      box(g,0,y+.51,2,w,.98,.1,0xd8e2d6);
      box(g,0,y+.55,2.08,w-.6,.44,.1,0x3d6b70);
      for(let x=-w/2+.6;x<w/2-.3;x+=.47)box(g,x,y+.55,2.16,.065,.65,.1,0xe6ecdf);
      box(g,0,y+.96,2.06,w+.02,.07,.21,0xffffea);
    }
    function shutter(g,x,y,z,w,h){
      box(g,x,y,z,w,h,.06,0x315760);
      for(let n=0;n<9;n++)box(g,x,y-.43*h+n*h*.108,z+.04,w,.025,.03,0x5e8486);
      for(let side of [-1,1])box(g,x+side*w*.48,y,z+.06,.055,h,.06,0x243d49);
    }
    const facades=[0xffc582,0x94c3bc,0xf6a58c,0xffe6ac,0xd7e4ce,0xf8d6aa,0xf2b38d,0xa1c8ca];
    const signs=[['Books & Paper','#04706c'],['Fresh fruit','#d54b29'],['TEA STALL','#13536b'],
      ['மயிலை காபி','#91351e'],['Mylai Stores','#126e72'],['MALAR BAKERY','#ae442b'],
      ['தமிழ் புத்தகம்','#005f73'],['Corner Café','#ad4526'],['மலர் நிலையம்','#1a6c65']];
    function shop(x,z,w,n,angle) {
      const g=group(background,x,.14,z); g.rotation.y=angle;
      const stages=1+Math.floor(random()*3),h=3.9+stages*3.05;
      const color=facades[n%facades.length],accent=[0x257676,0xe75a38,0x217a8b,0xcf4b32][n%4];
      box(g,0,h*.5,-3.5,w,h,7,color);
      box(g,0,h,0,w+.18,.24,.7,0xffebc6);
      box(g,0,h+.42,-.1,w,.75,.22,color);
      for(let i=0;i<2;i++){
        const sx=w*(-.25+.5*i);
        if((n+i)%3===0)shutter(g,sx,1.42,.04,w*.415,2.66);
        else{
          box(g,sx,1.4,.065,w*.423,2.68,.15,0x254347);
          for(let ix=-1;ix<=1;ix++) {
            box(g,sx+ix*w*.125,1.75,.15,w*.112,1.57,.05,0x467c80);
            box(g,sx+ix*w*.125,2.38,.197,w*.102,.13,.05,0xffdf91);
          }
          box(g,sx,.39,.27,w*.46,.78,.44,accent);
        }
      }
      for(let i=0;i<stages;i++){
        for(let k=0;k<3;k++){
          const sx=w*(-.318+k*.318);
          box(g,sx,5.19+i*3,.072,w*.212,1.84,.2,0xf5ead5);
          box(g,sx,5.19+i*3,.20,w*.192,1.61,.12,0x254856);
          box(g,sx,5.19+i*3,.29,.049,1.62,.1,0xf7eedf);
          box(g,sx,6.13+i*3,.29,w*.25,.13,.72,0xffefd3);
        }
        if((n+i)%2)balcony(g,3.95+i*3,w);
      }
      box(g,0,3.57,.17,w-.2,.78,.17,accent);
      const [name,bg]=signs[n%signs.length];
      label(g,0,3.57,.273,w*.895,.76,0,name,bg,'#fff7dd');
      for(let j=0;j<14;j++){
        const xx=(j-6.5)*(w-.3)/14, c=j%2?accent:0xffe7b9;
        box(g,xx,2.88,.75,(w-.26)/14,.09,1.57,c).rotation.x=.27;
        box(g,xx,2.61,1.5,(w-.26)/14,.23,.09,c);
      }
      for(let i=0;i<2;i++){
        cyl(g,-1.45+i*1.85,h+1.01,-1.7,.76,1.83,0x3a5354);
        for(let j=0;j<4;j++)cyl(g,-1.45+i*1.85,h+.35+j*.43,-1.7,.786,.072,0x293f47);
        cyl(g,-1.45+i*1.85,h+1.96,-1.7,.48,.14,0x273f43);
      }
      if(n%2) {
        box(g,w*.41,4.5,.44,.12,1,1.2,0xf3d29a);
        label(g,w*.41-.066,4.5,.44,1.07,.84,-Math.PI/2,'24h',bg,'#ffeeb5');
      }
    }
    for(let i=0;i<11;i++)shop(-31.7+7.5*i,-3.92-random()*.78,7.38,i,0);
    for(let i=0;i<7;i++)shop(7.4+7.65*i,11.6+random(),7.58,i+5,Math.PI);
    for(let i=0;i<36;i++){
      const h=6+random()*17;
      box(background,random()*108-40,h/2,-16-random()*11,8,h,5,[0xe2bca3,0xf0e5d2,0x91babb][i%3]);
      if(i<20)box(background,random()*43+12,h*.46,20+random()*8,8,h,6,0xebddd2);
    }
    for(let i=0;i<8;i++)box(background,50+i,6,6*i-20,9,14+random()*12,8,0xb6c9c9);
    function palm(x,z,h,s) {
      const g=group(background,x,.15,z),a=(random()-.5)*1.65;
      let last=[0,0,0];
      for(let i=0;i<8;i++){
        const next=[a*Math.sin((i+1)/8*1.7),h*(i+1)/8,0];
        rod(g,last,next,.185-.009*i,i%2?0x98794f:0x8f704b);last=next;
      }
      const crown=group(g,...last);
      for(let k=0;k<11;k++){
        const frond=group(crown);frond.rotation.y=(k+random()*.3)*2*Math.PI/11;
        const dip=random()*1.45, size=s*(.85+random()*.22),c=[0x29835f,0x287259,0x4a9658,0x7ca843][k%4];
        const points=[];
        for(let j=0;j<10;j++){
          const u=j/10, d=(j+1)/10;
          const fn=t=>1.1*Math.sin(t*2.35)-t*t*dip-.38*t;
          const rad=t=>.47*Math.sin(.04+t*Math.PI);
          for(const side of [-1,1]) {
            points.push(u*size,fn(u),0, d*size,fn(d),0,(u+.12)*size,fn(u)-.28,side*rad(u),
                        d*size,fn(d),0,(u+.12)*size,fn(u)-.28,side*rad(u),(d+.102)*size,fn(d)-.29,side*rad(d));
          }
        }
        const geom=new T.BufferGeometry();geom.setAttribute('position',new T.Float32BufferAttribute(points,3));
        geom.computeVertexNormals();const m=mat(c,true);m.side=T.DoubleSide;
        mesh(frond,geom,m,0,0,0);
      }
      for(let n=0;n<4;n++)oval(crown,random()*.41,.07,random()*.36,.2,.24,.2,0x8f8e32);
    }
    function tree(x,z,h) {
      const g=group(background,x,.13,z);
      cyl(g,0,h/2,0,.14,h,0x735144);
      for(let i=0;i<9;i++){
        const a=i/8*Math.PI*2,u=Math.sin(a),q=Math.cos(a);
        const size=.85+random()*.65;
        if(i%3===0)rod(g,[0,h*.51,0],[u*1.18,h,q*1.18],.1,0x735144);
        mesh(g,rock,mat([0x4f9256,0x76a94f,0x35835c,0x337d56][i%4],true),
          u*1.19,h+.25+random()*.93,q*1.2,size*1.2,size*.91,size);
      }
      mesh(g,rock,mat(0x72a94c,true),0,h+1.35,0,1.7,1.27,1.4);
    }
    for (const [x,z,h] of [[-22,-2,6.3],[-10,-2.1,5.1],[5.7,-1.57,6.6],[12,8.5,5.9],[23,-2,6], [33,8,7]])palm(x,z,h,2.38);
    for(const [x,z,h] of [[-29,-2,3.6],[-16.7,-1.96,3.2],[11,-2,4.2],[18,8.6,3.1],[28,-1.44,3.8],[34,9.3,3.6],[-39,8.6,4]])tree(x,z,h);
    for(const x of [-24,-15,5.8,12.5,19,27,37]){
      const g=group(background,x,.13,-1.32);
      box(g,0,.23,0,2.56,.46,.86,0xd77a55,.065);
      for(let j=0;j<10;j++){
        mesh(g,rock,mat([0x407e49,0x5c953f,0x237456][j%3],true),-.98+j*.216,.65+random()*.24,(random()-.5)*.4,.38,.31,.34);
        if(j%2===0)oval(g,-.98+j*.216,.91+random()*.2,.05,.14,.13,.12,0xed6870);
      }
    }
    for(let x=-29;x<=38;x+=15.9){
      const pole=group(background,x,.1,-.61);
      cyl(pole,0,3,0,.063,6,0x4d5864);
      rod(pole,[0,5.98,0],[0,6.5,1.73],.06,0x4d5864);
      box(pole,0,6.49,1.93,.37,.117,.79,0x394655,.05);
      box(pole,0,6.43,1.92,.29,.045,.65,0xfff2c8);
    }
    for(let x=-34;x<38;x+=12) {
      cyl(background,x,3.7,-2.4,.076,7.4,0x6c766e);
      box(background,x,7.08,-2.4,.13,.075,1.1,0x4b5252);
      for(let k=0;k<2;k++){
        const z=-2.9+k*.82;
        const path=new T.CatmullRomCurve3([v(x,7.1,z),v(x+6,6.52-k*.3,z),v(x+12,7.1,z)]);
        mesh(background,new T.TubeGeometry(path,14,.014,4,false),0x314451,0,0,0).castShadow=false;
      }
    }
    const sign=group(background,1.83,.15,-.54);
    cyl(sign,0,1.28,0,.05,2.55,0x4a5861);
    box(sign,0,2.29,0,.08,.86,.86,0xffffff,.018);
    const signal=group(scene,.02,0,7.57);
    cyl(signal,0,2.4,0,.089,4.8,0x354552);
    rod(signal,[0,4.75,0],[0,4.75,-5.98],.077,0x354552);
    for(const z of [-2.32,-5.82]){
      box(signal,0,4.32,z,.29,1.29,.53,0x142730,.09);
      for(let i=0;i<3;i++){
        const lamp=cyl(signal,-.16,4.71-i*.389,z,.155,.083,i?0x344350:new T.MeshBasicMaterial({color:0xff3626}));
        lamp.rotation.z=Math.PI/2;
      }
    }
    const trafficSign=document.createElement('canvas'); trafficSign.width=trafficSign.height=128;
    const signCtx=trafficSign.getContext('2d');
    signCtx.fillStyle='#0c65ac';signCtx.fillRect(0,0,128,128);
    signCtx.fillStyle='white';signCtx.beginPath();signCtx.moveTo(64,8);signCtx.lineTo(120,110);signCtx.lineTo(8,110);signCtx.fill();
    signCtx.lineCap='round';signCtx.strokeStyle='#1f2934';signCtx.lineWidth=7;
    signCtx.fillStyle='#1f2934';signCtx.beginPath();signCtx.arc(66,46,6.8,0,6.3);signCtx.fill();
    for(let pts of [[[63,58],[57,76],[74,92]],[[57,76],[45,91]],[[48,70],[63,58],[78,70]]]){
      signCtx.beginPath();pts.forEach(p=>signCtx.lineTo(...p));signCtx.stroke();
    }
    for(let i=0;i<5;i++)signCtx.fillRect(24+i*17,100,12,5);
    const tex=new T.CanvasTexture(trafficSign);tex.colorSpace=T.SRGBColorSpace;
    mesh(sign,new T.PlaneGeometry(.789,.789),new T.MeshBasicMaterial({map:tex}),-.041,2.29,0).rotation.y=-Math.PI/2;
    batch(road);batch(background);
    return {scene,palette,mat,mesh,box,oval,cyl,rod,group,label,stains,batch,sun,signal,
            background,road,roller,ball,rock,cube,random,v};
  }
  root.SightlineStreet = createWorld;
})(globalThis);
