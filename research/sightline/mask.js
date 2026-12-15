(function(root) {
  'use strict';
  // The same posed meshes are used in both passes. Shadows and signage must not count as a person.
  root.SightlineMask = function(T, renderer, scene, actors) {
    const w=216, h=348, fullW=1280, fullH=720;
    const target=new T.WebGLRenderTarget(w,h,{depthBuffer:true});
    const camera=new T.PerspectiveCamera(28,fullW/fullH,.068,118);
    const pixels=new Uint8Array(w*h*4);
    const black=new T.Color(0), dark=new T.MeshBasicMaterial({color:0,fog:false});
    const white=new T.MeshBasicMaterial({color:0xffffff,fog:false});
    const change=[];
    for(const [group,mask] of [[actors.person,white],[actors.van,dark]]){
      group.traverse(node=>{
        if(node.isMesh && !node.material.transparent){
          node.layers.enable(2);
          change.push([node,node.material,mask]);
        }
      });
    }
    camera.layers.set(2);
    function count(){
      renderer.render(scene,camera);
      renderer.readRenderTargetPixels(target,0,0,w,h,pixels);
      let total=0;
      for(let i=0;i<pixels.length;i+=4)total+=pixels[i]>127;
      return total;
    }
    return function measure(s) {
      camera.clearViewOffset();
      camera.position.set(...s.eye);
      camera.fov=s.mode==='red'?45:28;
      camera.lookAt(0,s.mode==='red'?1.64:1.06,3.44);
      camera.updateProjectionMatrix();camera.updateMatrixWorld();
      const mid=new T.Vector3(0,.896,s.z).project(camera);
      const x=Math.round((1+mid.x)*fullW/2)-w/2, y=Math.round((1-mid.y)*fullH/2)-h/2;
      camera.setViewOffset(fullW,fullH,x,y,w,h);
      const background=scene.background,shadow=renderer.shadowMap.enabled;
      const walker=actors.person.visible,van=actors.van.visible,oldTarget=renderer.getRenderTarget();
      try{
        renderer.setRenderTarget(target);
        renderer.shadowMap.enabled=false;
        scene.background=black;
        change.forEach(([node,original,mask])=>node.material=mask);
        actors.person.visible=true; actors.van.visible=true;
        const visible=count();
        actors.van.visible=false;
        const total=count();
        if(!total || visible>total)throw Error('Invalid silhouette area');
        return {visible,total,fraction:visible/total};
      }finally{
        actors.person.visible=walker;actors.van.visible=van;
        scene.background=background;
        change.forEach(([node,original])=>node.material=original);
        renderer.shadowMap.enabled=shadow;
        renderer.setRenderTarget(oldTarget);
      }
    };
  };
})(globalThis);
