(function(root) {
  'use strict';
  const G=root.SightlineGeometry;
  root.SightlineActors = function(T,world) {
    const {scene,box,group,cyl,oval,rod,label,stains,batch,palette:P}=world;
    const bright=color=>new T.MeshBasicMaterial({color});
    const rubber=0x172431, silver=0xbfcbd0,glint=0x82b4bf,blue=0x008ad5;
    const stops=bright(0xff4430),reverse=bright(0xfaf9e9), running=bright(0xffda86);
    function wheel(g,x,z,r) {
      const tire=group(g,x,r,z),side=Math.sign(z)||1;
      const disc=(w,d,offset,c)=>{const m=cyl(tire,0,0,side*offset,w,d,c);m.rotation.x=Math.PI/2;};
      disc(r,.23,0,rubber);disc(r*.68,.04,.111,0x455360);
      disc(r*.58,.02,.14,silver);disc(r*.29,.024,.15,0x4e6069);
      disc(r*.17,.026,.16,0xe2e6e7);
      for(let i=0;i<6;i++){
        const a=i*Math.PI/3;
        const m=box(tire,Math.sin(a)*r*.414,Math.cos(a)*r*.414,side*.156,r*.18,r*.208,.012,0x213945);
        m.rotation.z=-a;
      }
    }
    function vanBody(){
      const van=group(scene);
      const paint=0xffb81c, trim=0x364651;
      stains(van,0,0,6.65,3.4,.83);
      box(van,-.05,.42,0,4.5,.38,1.89,rubber,.145);
      box(van,0,.77,0,4.8,1.06,2.2,paint,.19);
      box(van,-.66,1.52,0,3.44,2.02,2.2,paint,.142);
      box(van,1.21,1.46,0,1.91,1.28,2.128,paint,.15);
      box(van,1.25,1.675,0,1.69,.813,2.155,P.glass,.12);
      box(van,2.073,1.66,0,.2,.773,1.938,P.glass,.07).rotation.z=.139;
      box(van,1.9,2.06,0,.44,.126,2.09,paint,.06);
      box(van,-.67,2.49,0,3.3,.107,2.12,0xffca4c,.05);
      for(let i=-3;i<=3;i++)box(van,-.66,2.55,i*.245,2.92,.014,.066,0xe69a20);
      box(van,-2.353,1.46,0,.1,1.94,1.97,0xe79a1b,.038);
      for (let side of [-1,1]){
        const z=side*1.1;
        wheel(van,-1.486,side*.982,.39);wheel(van,1.476,side*.982,.39);
        box(van,-.64,.95,z,3.25,.059,.024,0xffebbe);
        box(van,-.64,.82,z,3.25,.127,.024,0xf58121);
        for(let i=0;i<5;i++)box(van,-1.95+i*.584,1.668,z, .028,1.37,.018,0xf9ae21);
        box(van,-.62,1.74,z,2.54,.725,.027,0xf8b424,.013);
        label(van,-.62,1.742,z*1.016,2.4,.44,side>0?0:Math.PI,'Sundaram   /   Parcel','#ffbd27','#213c4b');
        box(van,.448,1.44,z*.992,.05,1.185,.035,0x80572e);
        box(van,.85,1.19,z,.25,.049,.041,trim);
        box(van,1.84,1.48,side*1.17,.18,.248,.205,trim,.07);
        box(van,.676,1.665,z*.982,.065,.844,.042,paint);
        box(van,1.93,1.467,side*1.082,.14,.37,.049,paint);
        box(van,1.285,1.946,side*1.082,1.046,.044,.022,glint);
        box(van,-2.405,1.49,side*.485,.03,1.75,.935,paint);
        box(van,-2.429,1.433,side*.756,.045,1.667,.051,silver);
        box(van,-2.446,1.235,side*.738,.045,.069,.29,trim);
        box(van,-2.424,.668,side*.954,.049,.406,.108,0xdb371b);
        box(van,-2.453,.696,side*.955,.029,.187,.088,stops);
        box(van,2.354,.932,side*.76,.12,.172,.393,reverse,.046);
        box(van,2.367,.806,side*.75,.064,.063,.293,running);
      }
      for(const x of [-2.391,2.34])box(van,x,.451,0,.187,.186,2.113,trim,.055);
      box(van,2.41,.915,0,.049,.3,.987,rubber);
      for(let k=0;k<3;k++)box(van,2.441,.831+k*.084,0,.016,.022,.906,silver);
      label(van,-2.49,.538,0,.64,.161,-Math.PI/2,'A E T H E R','#f4d52a','#16212d');
      box(van,-2.431,2.407,0,.032,.059,.525,stops);
      batch(van);return van;
    }
    function carBody() {
      const car=group(scene);
      stains(car,0,0,5.82,2.96,.81);
      box(car,0,.407,0,4.24,.41,1.72,rubber,.17);
      box(car,-.033,.705,0,4.396,.877,1.91,blue,.25);
      box(car,-.166,1.1,0,2.917,.89,1.72,0x1f4255,.25);
      box(car,-.18,1.51,0,2.31,.15,1.621,0x119add,.07);
      box(car,-.168,1.586,0,1.474,.018,1.192,0x25465b,.009);
      box(car,1.283,1.249,0,.105,.717,1.606,P.glass,.05).rotation.z=.735;
      box(car,-1.636,1.216,0,.122,.756,1.56,0x284e63,.05).rotation.z=-.52;
      box(car,1.677,1.03,0,.96,.119,1.77,blue,.054).rotation.z=-.075;
      for(let side of [-1,1]) {
        for(let x of [-1.429,1.465])wheel(car,x,side*.845,.332);
        box(car,-.239,1.269,side*.87,.078,.456,.058,rubber);
        box(car,1.21,1.26,side*.807,.082,.64,.069,blue).rotation.z=.672;
        box(car,-1.49,1.23,side*.789,.113,.666,.093,blue).rotation.z=-.411;
        box(car,-.144,1.075,side*.929,2.6,.033,.037,glint);
        box(car,.926,1.197,side*.976,.259,.141,.203,blue,.052);
        for(let x of [-.986,.054])box(car,x,.929,side*.95,.201,.03,.021,silver);
        box(car,-.099,.43,side*.933,2.097,.098,.052,0x096795);
        box(car,-2.19,.847,side*.591,.093,.125,.537,stops,.045);
        box(car,2.117,.855,side*.599,.132,.121,.519,reverse,.046);
        box(car,2.116,.592,side*.745,.131,.11,.19,0x18364a,.041);
      }
      box(car,2.176,.615,0,.062,.271,.981,0x1e3547,.026);
      box(car,2.205,.651,0,.07,.11,.481,0xf7f4df);
      box(car,-2.22,.571,0,.064,.137,.456,0xf3f3ed);
      batch(car);return car;
    }
    function auto(x,z) {
      const a=group(scene,x,0,z);a.rotation.y=.08;
      stains(a,0,0,4.1,2.46,.7);
      for(const side of [-1,1])wheel(a,-.779,side*.595,.228);
      wheel(a,1.006,0,.258);
      box(a,-.04,.633,0,2.442,.708,1.471,0xf7af20,.23);
      box(a,-.457,1.232,0,1.536,1.118,1.486,0x263132,.16);
      box(a,.717,1.25,0,.742,.74,1.339,0x224156,.196);
      box(a,.651,1.755,0,1.112,.174,1.448,0x222d30,.076);
      box(a,-1.201,1.45,0,.091,.376,1.01,0x355665,.044);
      box(a,-1.239,.751,0,.095,.078,1.303,0x174733);
      for(const side of [-1,1]){
        box(a,-1.229,.529,side*.504,.101,.24,.132,0xdb422f);
        box(a,.304,1.33,side*.684,.08,.96,.062,0xffc933);
      }
      batch(a);
    }
    auto(35,1.05);auto(29.5,1.09);auto(32.6,1.08);auto(-32,1.13);
    function scooter(){
      const b=group(scene);
      stains(b,0,0,2.9,1,.8);
      for(let x of [-.61,.68])wheel(b,x,0,.261);
      box(b,-.24,.459,0,1.19,.43,.537,0x1566b3,.131);
      box(b,-.23,.722,0,1.12,.183,.521,rubber,.091);
      box(b,.46,.746,0,.182,.68,.439,blue,.085).rotation.z=.15;
      box(b,.49,1.029,0,.427,.235,.618,blue,.088);
      box(b,.69,1.021,0,.122,.172,.412,reverse,.055);
      box(b,-.828,.577,0,.114,.109,.356,stops,.048);
      oval(b,-.093,1.111,0,.244,.417,.25,0x156098).rotation.z=-.29;
      oval(b,.045,1.632,0,.194,.218,.177,0x223040);
      oval(b,.132,1.616,0,.122,.113,.146,0x506777);
      for(const side of [-1,1]){
        rod(b,[-.145,.88,side*.099],[.235,.673,side*.25],.117,0x283448);
        rod(b,[.235,.673,side*.25],[.14,.3,side*.205],.085,0x354864);
        rod(b,[-.005,1.328,side*.211],[.259,1.085,side*.308],.081,0x226696);
        rod(b,[.259,1.085,side*.308],[.437,1.04,side*.28],.059,0x994e33);
      }
      batch(b);return b;
    }
    const person=group(scene),trunk=group(person),legs=[],arms=[];
    const red=0xff3722,navy=0x202e48,skin=0x99553b, hair=0x211c24;
    stains(person,0,0,.81,.74,.46);
    oval(trunk,0,1.15,.01,.205,.344,.153,red);
    box(trunk,0,1.094,.01,.39,.395,.293,red,.09);
    oval(trunk,0,.954,0,.193,.136,.142,navy);
    cyl(trunk,0,1.445,.015,.069,.162,skin);
    oval(trunk,0,1.603,.025,.12,.157,.135,skin);
    oval(trunk,0,1.681,.008,.133,.11,.15,hair);
    oval(trunk,0,1.614,-.052,.13,.117,.096,hair);
    oval(trunk,0,1.612,-.167,.084,.089,.072,hair);
    oval(trunk,0,1.584,.151,.027,.029,.029,skin);
    box(trunk,0,1.243,-.159,.338,.391,.182,0x1b4151,.065);
    box(trunk,0,1.232,-.25,.275,.137,.048,0xe29225,.021);
    for(const k of [-1,1]){
      oval(trunk,.063*k,1.618,.144,.013,.011,.007,0x1b1820);
      rod(trunk,[.133*k,1.386,-.155],[.134*k,1.304,.133],.023,0x172f43);
      rod(trunk,[.134*k,1.304,.133],[.166*k,1.039,.056],.019,0x173d50);
      const hip=group(person,k*.096,.949,0),knee=group(hip,0,-.439,0),ankle=group(knee,0,-.447,0);
      rod(hip,[0,0,0],[0,-.439,0],.084,navy);
      oval(knee,0,0,0,.083,.083,.083,navy);
      rod(knee,[0,0,0],[0,-.407,0],.065,navy);
      cyl(knee,0,-.42,0,.056,.101,0xf3eae2);
      box(ankle,0,-.006,.057,.153,.108,.263,0xfff4e0,.048);
      box(ankle,0,-.045,.057,.155,.037,.265,0xd5c2a1,.016);
      const shoulder=group(trunk,k*.226,1.332,0),elbow=group(shoulder,0,-.314,0);
      oval(shoulder,0,-.006,0,.079,.085,.083,red);
      cyl(shoulder,0,-.09,0,.078,.18,red);
      cyl(shoulder,0,-.24,0,.056,.155,skin);
      oval(elbow,0,0,0,.055,.06,.058,skin);
      cyl(elbow,0,-.146,0,.044,.289,skin);
      oval(elbow,0,-.314,0,.049,.073,.055,skin);
      arms.push({k,shoulder,elbow});legs.push({k,hip,knee,ankle});
    }
    function walk(time) {
      const phase=time*2*Math.PI*1.025+.22;
      const stride=.313;
      let drop=0;
      for(const leg of legs){
        const a=phase+(leg.k<0?Math.PI:0),support=Math.sin(a)>=0;
        const progress=(a%(Math.PI*2))/Math.PI;
        const dz=support?stride*(1-2*progress):-stride*Math.cos((progress-1)*Math.PI);
        const lift=support?0:Math.max(0,-Math.sin(a))*.125;
        drop=Math.max(drop, .886-Math.sqrt(.886**2-dz**2));
        leg.delta=dz;leg.lift=lift;
      }
      trunk.position.y=-drop-.007;
      trunk.rotation.y=.116*Math.sin(phase);
      for(const {hip,knee,ankle,delta,lift} of legs){
        hip.position.y=.942-drop;
        const L1=.439,L2=.447,dy=hip.position.y-.066-lift;
        const d=Math.min(L1+L2-.00001,Math.hypot(dy,delta));
        const flex=Math.acos(G.clamp((d*d-L1*L1-L2*L2)/(2*L1*L2),-1,1));
        hip.rotation.x=-Math.atan2(delta,dy)-Math.atan2(L2*Math.sin(flex),L1+L2*Math.cos(flex));
        knee.rotation.x=flex;
        ankle.rotation.x=-hip.rotation.x-flex+lift*2;
      }
      for(const {k,shoulder,elbow} of arms){
        shoulder.rotation.x=-k*.42*Math.cos(phase)+.12;
        shoulder.rotation.z=k*.085;
        elbow.rotation.x=-.39+k*.118*Math.cos(phase);
      }
    }
    const van=vanBody(),car=carBody(),bike=scooter();
    function update(s){
      van.position.set((s.box[0][0]+s.box[1][0])/2,0,(s.box[0][2]+s.box[1][2])/2);
      car.position.set(s.eye[0]-.29,0,s.eye[2]);
      car.visible = s.mode!=='bike';
      bike.visible = s.mode==='bike';
      bike.position.set(s.eye[0]-.05,0,s.eye[2]);
      world.signal.visible=s.mode==='red';
      person.position.z=s.z;walk(s.t);
    }
    return {van,car,bike,person,update};
  };
})(globalThis);
