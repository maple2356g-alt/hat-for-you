'use strict';
// Local inference only. The worker's only network reads are these same-origin model files.
importScripts('./vision.js');
const api = self.faceapi, tf = api.tf;
class NonDOM {}
api.env.setEnv({Canvas:NonDOM, Image:NonDOM, Video:NonDOM, ImageData:self.ImageData, fetch:self.fetch.bind(self)});
const base = new URL('.', self.location.href).href;
let networks;
async function prepare() {
  let fast=false;
  if(typeof WebAssembly==='object'){
    try{tf.setWasmPaths(base);tf.setThreadsCount(1);fast=await tf.setBackend('wasm')}catch{}
  }
  if(!fast)await tf.setBackend('cpu');
  await tf.ready();
  const [,,silhouette] = await Promise.all([
    api.nets.tinyFaceDetector.loadFromUri(base),
    api.nets.faceLandmark68Net.loadFromUri(base),
    tf.loadGraphModel(base+'model.json').catch(()=>null)
  ]);
  return silhouette;
}
async function analyse(image,net) {
  const {width,height,data}=image;
  const pixels=new Uint8Array(width*height*3);
  for(let i=0,k=0;i<data.length;i+=4){pixels[k++]=data[i];pixels[k++]=data[i+1];pixels[k++]=data[i+2]}
  const input=tf.tensor3d(pixels,[height,width,3],'int32');
  try{
    const scan=async(size,scoreThreshold)=>api.detectAllFaces(input,new api.TinyFaceDetectorOptions({inputSize:size,scoreThreshold})).withFaceLandmarks();
    let candidates=await scan(416,.35);
    if(!candidates.length)candidates=await scan(544,.25);
    const faces=candidates.sort((a,b)=>b.detection.box.area-a.detection.box.area).slice(0,6).map(f=>f.landmarks.positions.map(p=>({x:p.x,y:p.y})));
    let mask;
    if(net){
      try{
        const result=tf.tidy(()=>net.predict(tf.image.resizeBilinear(input,[256,256]).div(255).expandDims(0)).slice([0,0,0,1],[1,256,256,1]));
        const seg=await result.data();
        mask=Uint8Array.from(seg,value=>Math.round(255*value));result.dispose();
      }catch{ /* Head geometry also works on its own. */ }
    }
    return {faces,mask};
  }finally{input.dispose()}
}
let chain=Promise.resolve();
self.onmessage=event=>{
  const {kind,id,image}=event.data;
  chain=chain.then(async()=>{
    if(!networks)networks=prepare();
    const net=await networks;
    if(kind!=='image'){self.postMessage({type:'ready'});return}
    const {faces,mask}=await analyse(image,net);
    self.postMessage({type:'result',id,faces,mask},mask?[mask.buffer]:[]);
  }).catch(error=>{
    networks=null;
    self.postMessage({type:'result',id,faces:[],error:String(error.message||'model unavailable').slice(0,160)});
  });
};
