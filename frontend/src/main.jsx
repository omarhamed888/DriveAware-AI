import React, {useEffect, useRef, useState} from 'react'
import {createRoot} from 'react-dom/client'
import Chart from 'chart.js/auto'
import './style.css'

const names = {mobilenetv2:'MobileNetV2', custom_cnn:'Custom CNN', efficientnetb0:'EfficientNetB0'}
const pages = [
  ['home','Overview','⌂'], ['live','Live monitoring','◉'], ['video','Video analysis','▷'],
  ['models','Model performance','▥'], ['datasets','Datasets','▤'], ['about','About project','ⓘ']
]
const pct = v => v == null ? '—' : (v * 100).toFixed(2) + '%'
const num = v => v == null ? '—' : Number(v).toLocaleString('en-US')
const resultsList = data => Object.entries(data.results || {}).filter(([k,v]) => v && typeof v.accuracy === 'number' && ['mobilenetv2_eye','custom_cnn_eye','efficientnetb0_eye','yawn_cnn'].includes(k))
const defaultSettings = {model:'mobilenetv2',eye_closed_threshold:.5,yawn_threshold:.55,use_ear_fusion:true,eye_warning_seconds:.9,eye_drowsy_seconds:1.8,alert_cooldown_seconds:5,audio_enabled:true}
async function request(url, options) {
  const response = await fetch(url,options)
  const result = await response.json()
  if(!response.ok) throw new Error(typeof result.detail==='string'?result.detail:JSON.stringify(result.detail))
  return result
}
function Card({children,className=''}) {return <section className={'card '+className}>{children}</section>}
function Notice({children,error=false}) {return <div role={error?'alert':'status'} className={'notice '+(error?'error':'')}>{children}</div>}
function Stat({label,value,detail}) {return <Card className="stat"><span>{label}</span><strong>{value}</strong><small>{detail}</small></Card>}
function Select({label,value,onChange,options,disabled}) {return <label className="field">{label}<select disabled={disabled} value={value} onChange={e=>onChange(e.target.value)}>{options.map(([v,n])=><option key={v} value={v}>{n}</option>)}</select></label>}
function Range({label,value,onChange,min,max,step=1,disabled}) {return <label className="field"><span className="range-label">{label}<b>{value}</b></span><input type="range" min={min} max={max} step={step} value={value} disabled={disabled} onChange={e=>onChange(+e.target.value)}/></label>}
function Check({label,value,onChange,disabled}) {return <label className="check"><input type="checkbox" checked={value} disabled={disabled} onChange={e=>onChange(e.target.checked)}/>{label}</label>}
function Plot({data,file,caption}) {return data.plots?.includes(file)?<figure><img src={'/plots/'+file} alt={caption}/><figcaption>{caption}</figcaption></figure>:<Notice>{caption} unavailable.</Notice>}
function LineChart({series,linear=false,xTitle='Epoch',yTitle='Accuracy (%)',height=270,min=0,max=100}) {
  const canvas=useRef(null)
  useEffect(()=>{
    const colors=['#a34f2b','#39756e','#596e9c','#8b7c62']
    const chart=new Chart(canvas.current,{type:'line',data:{datasets:series.map((s,i)=>({label:s.name,data:s.values,borderColor:colors[i%4],backgroundColor:colors[i%4],pointRadius:s.values.length<35?2.5:0,tension:.12,spanGaps:false,borderWidth:2,borderDash:s.dashed?[6,4]:[]}))},options:{responsive:true,maintainAspectRatio:false,animation:false,interaction:{mode:'nearest',intersect:false},plugins:{legend:{position:'bottom',labels:{boxWidth:12,usePointStyle:true}}},scales:{x:{type:'linear',title:{display:true,text:xTitle},grid:{display:false},ticks:linear?{}:{precision:0}},y:{min,max,title:{display:true,text:yTitle},grid:{color:'#eeeae4'}}}}})
    return ()=>chart.destroy()
  },[series,linear,xTitle,yTitle,min,max])
  return <div className="chart" style={{height}}><canvas ref={canvas} aria-label={yTitle+' chart'} role="img"/></div>
}
function Table({headers,rows}) {return <div className="table-wrap"><table><thead><tr>{headers.map(h=><th key={h}>{h}</th>)}</tr></thead><tbody>{rows.map((r,i)=><tr key={i}>{r.map((v,j)=><td key={j}>{v??'—'}</td>)}</tr>)}</tbody></table></div>}
function ModelSelect({data,value,onChange,disabled}) {return <Select label="Eye classifier" value={value} onChange={onChange} disabled={disabled} options={(data.models||[]).map(m=>[m.key,names[m.key]||m.name])}/>}
function Overview({data,go}) {
  const results=resultsList(data), eyes=results.filter(([k])=>k.endsWith('_eye')).sort((a,b)=>b[1].accuracy-a[1].accuracy)
  const histories=results.filter(([k])=>data.histories?.[k]?.history)
  const [selected,setSelected]=useState(histories[0]?.[0]||'')
  const h=data.histories?.[selected]?.history||{}
  const series=[['accuracy','Training'],['val_accuracy','Validation']].map(([k,name])=>({name,values:(h[k]||[]).map((y,i)=>({x:i+1,y:y*100})),dashed:k==='val_accuracy'}))
  return <>
    <section className="hero"><div><div className="eyebrow">DRIVER MONITORING</div><h1>Stay alert.<br/>Drive aware.</h1><p>Monitor eye closure and yawning, or review a recorded drive for signs of fatigue.</p><div className="actions"><button onClick={()=>go('live')}>Start monitoring</button><button className="light" onClick={()=>go('video')}>Analyze a video</button></div></div><img src="/static/drive.jpg" alt="Road stretching through a mountain landscape"/></section>
    <div className="stats">
      <Stat label="Eye test accuracy" value={pct(eyes[0]?.[1]?.accuracy)} detail={(eyes[0]?.[1]?.display_name||'Eye classifier')+' · MRL test'}/>
      <Stat label="Yawn test accuracy" value={pct(data.results?.yawn_cnn?.accuracy)} detail="Yawn CNN · held-out images"/>
      <Stat label="Dataset images" value={num(Object.values(data.datasets||{}).reduce((a,v)=>a+(v.total_images||0),0))} detail="MRL Eye + Yawn-Eye"/>
    </div>
    <div className="columns"><Card><div className="section-head"><h2>Training accuracy</h2><select aria-label="Training model" value={selected} onChange={e=>setSelected(e.target.value)}>{histories.map(([k,v])=><option key={k} value={k}>{v.display_name}</option>)}</select></div>{h.accuracy?<LineChart series={series}/>:<Notice>No training history found.</Notice>}</Card>
    <Card><h2>Model files</h2>{Object.entries(data.components||{}).map(([name,ok])=><div className="model-row" key={name}><span>{name}</span><span className={'pill '+(ok?'ok':'bad')}>{ok?'Available':'Missing'}</span></div>)}<button className="secondary full" onClick={()=>go('models')}>View model performance →</button></Card></div>
    <p className="muted footer-note">Image test accuracy does not measure real-world driver safety. This project is for controlled demonstrations only.</p>
  </>
}
function Live({data,go}) {
  const [cfg,setCfg]=useState({...defaultSettings,model:data.models?.[0]?.key||'mobilenetv2'})
  const [devices,setDevices]=useState([]), [device,setDevice]=useState('')
  const [phase,setPhase]=useState('off'),[result,setResult]=useState(null),[error,setError]=useState(''),[soundError,setSoundError]=useState('')
  const video=useRef(null), ws=useRef(null), stream=useRef(null), active=useRef(0),timer=useRef(null), audio=useRef(null)
  const set=(k,v)=>setCfg(c=>({...c,[k]:v}))
  const working=phase!=='off'
  function release(){
    active.current++
    clearTimeout(timer.current)
    if(ws.current){ws.current.onclose=null;ws.current.close();ws.current=null}
    stream.current?.getTracks().forEach(t=>t.stop());stream.current=null
    if(video.current)video.current.srcObject=null
  }
  function stop(){release();setPhase('off');setResult(null)}
  useEffect(()=>{audio.current=new Audio('/assets/alert.wav');navigator.mediaDevices?.enumerateDevices().then(d=>setDevices(d.filter(x=>x.kind==='videoinput'))).catch(()=>{});return ()=>{release();audio.current?.pause()}},[])
  function testSound(){if(!audio.current)return;audio.current.currentTime=0;audio.current.play().then(()=>setSoundError('')).catch(()=>setSoundError('Audio playback blocked. Click Test sound to retry.'))}
  async function start(){
    setError('');setSoundError('');setResult(null);setPhase('connecting')
    const token=++active.current
    try{
      if(!navigator.mediaDevices?.getUserMedia)throw new Error('Open DriveAware on localhost or HTTPS to access your camera.')
      // Unlock the browser audio element during the start gesture, without sounding an alert.
      if(cfg.audio_enabled&&audio.current){const a=audio.current;a.muted=true;a.play().then(()=>{a.pause();a.currentTime=0;a.muted=false}).catch(()=>{a.muted=false})}
      const s=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:640},height:{ideal:480},...(device?{deviceId:{exact:device}}:{})},audio:false})
      if(token!==active.current){s.getTracks().forEach(t=>t.stop());return}
      stream.current=s;video.current.srcObject=s;await video.current.play()
      if(token!==active.current)return
      navigator.mediaDevices.enumerateDevices().then(d=>setDevices(d.filter(x=>x.kind==='videoinput'))).catch(()=>{})
      const socket=new WebSocket((location.protocol==='https:'?'wss:':'ws:')+'//'+location.host+'/ws/live');ws.current=socket
      const canvas=document.createElement('canvas'),ctx=canvas.getContext('2d')
      function frame(){
        if(token!==active.current||socket.readyState!==WebSocket.OPEN)return
        if(!video.current?.videoWidth){timer.current=setTimeout(frame,100);return}
        canvas.width=Math.min(640,video.current.videoWidth);canvas.height=Math.round(canvas.width*video.current.videoHeight/video.current.videoWidth)
        ctx.setTransform(-1,0,0,1,canvas.width,0);ctx.drawImage(video.current,0,0,canvas.width,canvas.height)
        canvas.toBlob(blob=>{if(blob&&token===active.current&&socket.readyState===WebSocket.OPEN)socket.send(blob)},'image/jpeg',.82)
      }
      socket.onopen=()=>socket.send(JSON.stringify(cfg))
      socket.onmessage=e=>{
        if(token!==active.current)return
        const msg=JSON.parse(e.data)
        if(msg.error){setError(msg.error);stop();return}
        if(msg.ready){setPhase('running');frame();return}
        setResult(msg)
        if(msg.alert?.triggered&&cfg.audio_enabled)testSound()
        timer.current=setTimeout(frame,45)
      }
      socket.onerror=()=>{if(token===active.current){setError('Unable to connect to the backend. Make sure FastAPI is running.');stop()}}
      socket.onclose=()=>{if(token===active.current){setError('Monitoring connection closed. Start again to reconnect.');stop()}}
      s.getVideoTracks().forEach(track=>track.onended=()=>{if(token===active.current){setError('Camera disconnected.');stop()}})
    }catch(e){if(token===active.current){setError(e.message);stop()}}
  }
  const snap=result?.snapshot,known=snap&&snap.status!=='UNKNOWN'
  return <>
    <p className="intro">Center one face in the camera. The detector analyzes eye closure and yawning in real time.</p>
    {error&&<Notice error>{error}</Notice>}{soundError&&<Notice>{soundError}</Notice>}
    <div className="monitor-layout"><Card className="monitor"><div className="section-head"><h2>Camera feed</h2><span className={'pill '+(phase==='running'?'ok':'')}>{phase==='running'?'Live':phase==='connecting'?'Connecting':'Camera off'}</span></div>
      <div className="feed">{result?<img src={result.image} alt="Annotated camera frame"/>:<div className="standby"><span>◉</span><strong>{phase==='connecting'?'Opening camera and loading models…':'Camera is off'}</strong><small>{phase==='connecting'?'First inference may take a moment.':'Start monitoring when you are ready.'}</small></div>}<video ref={video} autoPlay playsInline muted hidden/></div>
      <div className="actions">{working?<button className="danger" onClick={stop}>Stop camera</button>:<button onClick={start} disabled={!data.models?.length||cfg.eye_drowsy_seconds<=cfg.eye_warning_seconds}>Start camera</button>}<button className="secondary" onClick={testSound} disabled={!cfg.audio_enabled}>Test sound</button></div>
      {result?.previews?.some(Boolean)&&<><h3>Model inputs</h3><div className="previews">{result.previews.map((x,i)=>x&&<figure key={i}><img src={x} alt={['Left eye','Right eye','Face'][i]}/><figcaption>{['Left eye','Right eye','Face'][i]}</figcaption></figure>)}</div><small className="muted">Face detector: {result.backend}</small></>}
    </Card><Card><h2>Driver readings</h2>
      {snap?<><div className={'signal '+snap.status.toLowerCase()}><strong>{snap.status}</strong><span>{snap.reasons?.join(' · ')}</span>{result.alert?.message&&<small>{result.alert.message}</small>}</div>
      {Object.entries({'Risk score':known?Math.round(snap.risk_score)+' / 100':'—','Eyes':result.eye_state,'Yawn':result.yawn_state,'Closed time':known?snap.closed_duration.toFixed(1)+' s':'—','PERCLOS · 15 s':known?pct(snap.perclos):'—','Blinks / yawns':snap.blink_count+' / '+snap.yawn_event_count}).map(([k,v])=><div className="model-row" key={k}><span>{k}</span><b>{v}</b></div>)}</>:<><div className="signal unknown"><strong>Standby</strong><span>Start the camera to see readings.</span></div><p className="muted">Warning after {cfg.eye_warning_seconds}s, drowsy after {cfg.eye_drowsy_seconds}s of continuous eye closure.</p><button className="secondary full" onClick={()=>go('video')}>Analyze a recording instead</button></>}
    </Card></div>
    <Card><details open={!working}><summary>Camera and alert settings</summary><div className="settings">
      <ModelSelect data={data} value={cfg.model} onChange={v=>set('model',v)} disabled={working}/>
      <Select label="Camera" value={device} onChange={setDevice} disabled={working} options={[['','Default camera'],...devices.filter(d=>d.deviceId).map((d,i)=>[d.deviceId,d.label||'Camera '+(i+1)])]}/>
      {[[ 'eye_closed_threshold','Eye closure threshold',.3,.85,.05],['yawn_threshold','Yawn threshold',.35,.85,.05],['eye_warning_seconds','Warning after (s)',.5,2.5,.1],['eye_drowsy_seconds','Drowsy after (s)',1,4,.1],['alert_cooldown_seconds','Alert cooldown (s)',2,15,.5]].map(([k,label,min,max,step])=><Range key={k} label={label} min={min} max={max} step={step} value={cfg[k]} onChange={v=>set(k,v)} disabled={working}/>)}
      <div><Check label="Audio alerts" value={cfg.audio_enabled} onChange={v=>set('audio_enabled',v)} disabled={working}/><Check label="EAR / MAR guard" value={cfg.use_ear_fusion} onChange={v=>set('use_ear_fusion',v)} disabled={working}/></div>
    </div>{cfg.eye_drowsy_seconds<=cfg.eye_warning_seconds&&<Notice error>Drowsy time must exceed warning time.</Notice>}</details></Card>
  </>
}
function VideoAnalysis({data}){
  const [demo,setDemo]=useState(false),[file,setFile]=useState(null),[model,setModel]=useState(data.models?.[0]?.key||'mobilenetv2'),[fusion,setFusion]=useState(true),[stride,setStride]=useState(3),[seconds,setSeconds]=useState(45),[busy,setBusy]=useState(false),[error,setError]=useState(''),[report,setReport]=useState(null)
  async function run(){
    setError('');setReport(null);setBusy(true)
    const form=new FormData();if(!demo)form.append('file',file)
    form.append('model',model);form.append('fusion',String(fusion));form.append('stride',String(demo?1:stride));form.append('seconds',String(demo?5:seconds))
    try{setReport(await request('/api/video',{method:'POST',body:form}))}catch(e){setError(e.message)}finally{setBusy(false)}
  }
  function download(){const url=URL.createObjectURL(new Blob([report.csv],{type:'text/csv'}));const a=document.createElement('a');a.href=url;a.download='driveaware.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}
  const rows=report?.rows||[],known=rows.filter(r=>r.status!=='UNKNOWN'),peak=known.length?Math.max(...known.map(r=>r.risk_score)):null
  const series=[['risk_score','Risk score',1],['eye_closed_prob','Eye closure %',100],['yawn_prob','Yawn %',100]].map(([key,name,factor])=>({name,values:rows.map(r=>({x:r.time_s,y:r[key]==null?null:r[key]*factor}))}))
  return <>
    <p className="intro">Upload a recording to review fatigue readings, events and a timestamped report.</p>
    <Card><div className="tabs"><button className={!demo?'selected':''} disabled={busy} onClick={()=>{setDemo(false);setReport(null)}}>Upload video</button><button className={demo?'selected':''} disabled={busy} onClick={()=>{setDemo(true);setReport(null)}}>Sample demo</button></div>
      {demo?<Notice>{data.demo_available?'Two Yawn-Eye example images repeat over five seconds in a staged sequence (local test stills or archived sample crops).':'Sample stills are not included in the GitHub repository. Restore the Yawn-Eye dataset or upload a recording.'}</Notice>:<label className="upload"><span>↑</span><strong>{file?file.name:'Choose a driver recording'}</strong><small>MP4, MOV, AVI, MKV · up to 200 MB</small><input aria-label="Choose a video" type="file" accept=".mp4,.mov,.avi,.mkv" disabled={busy} onChange={e=>{setFile(e.target.files[0]||null);setReport(null)}}/></label>}
      <div className="settings"><ModelSelect data={data} value={model} onChange={v=>{setModel(v);setReport(null)}} disabled={busy}/><Check label="EAR / MAR guard" value={fusion} onChange={v=>{setFusion(v);setReport(null)}} disabled={busy}/>{!demo&&<><Range label="Sample every N frames" value={stride} onChange={v=>{setStride(v);setReport(null)}} min={1} max={10} disabled={busy}/><Range label="Scan up to (seconds)" value={seconds} onChange={v=>{setSeconds(v);setReport(null)}} min={5} max={180} step={5} disabled={busy}/></>}</div>
      <button disabled={busy||!data.models?.length||(demo?!data.demo_available:!file)} onClick={run}>{busy?'Analyzing…':demo?'Run sample':'Analyze video'}</button>
      {busy&&<p className="muted" role="status">Running the original classifiers. Longer clips and the first model load may take a while.</p>}{error&&<Notice error>{error}</Notice>}
    </Card>
    {report&&<><div className="section-head report-head"><div><h2>Analysis report</h2><p className="muted">{rows.length} samples · {rows.at(-1)?.time_s}s · {rows.length?Math.round(100*known.length/rows.length):0}% trackable · {report.backend}</p></div><button className="secondary" onClick={download}>Download CSV ↓</button></div>
      {known.length<rows.length&&<Notice>{known.length?'Tracking was lost in part of the clip. Gaps are marked UNKNOWN.':'No usable face and eye readings. Try a bright, front-facing recording.'}</Notice>}
      <div className="stats"><Stat label="Drowsy events" value={report.drowsy} detail="Entries into Drowsy"/><Stat label="Yawns" value={report.yawns} detail={report.blinks+' brief blinks'}/><Stat label="Peak risk" value={peak==null?'—':Math.round(peak)+' / 100'} detail="Rule-based score"/></div>
      {known.length>0&&<Card><h2>Fatigue timeline</h2><LineChart series={series} xTitle="Seconds" yTitle="Score / probability (%)" linear height={310}/><small className="muted">Alerts use timing rules and PERCLOS. The curves show risk and raw CNN probabilities.</small></Card>}
      <div className="columns"><Card><h2>Events</h2>{report.events.length?<Table headers={Object.keys(report.events[0])} rows={report.events.map(e=>Object.values(e).map(v=>typeof v==='object'?JSON.stringify(v):v))}/>:<p className="muted">No sustained events in tracked frames.</p>}</Card><Card><h2>{report.flagged?'First flagged frame':'Last sampled frame'}</h2><figure><img src={report.image} alt="Annotated video result"/></figure></Card></div>
    </>}
  </>
}
function Performance({data}){
  const results=resultsList(data),[selected,setSelected]=useState(results[0]?.[0]||''),[tab,setTab]=useState('details')
  const r=data.results?.[selected]||{}
  const series=results.filter(([,v])=>v.roc_curve?.fpr?.length).map(([,v])=>({name:v.display_name,values:v.roc_curve.fpr.map((x,i)=>({x:x*100,y:v.roc_curve.tpr[i]*100}))})).concat([{name:'Chance',values:[{x:0,y:0},{x:100,y:100}],dashed:true}])
  return <>
    <p className="intro">Held-out image classification tests at a 0.50 threshold. These are not end-to-end driving safety results.</p>
    <Card><h2>Test results</h2><Table headers={['Classifier','Accuracy','Test set','Images','Precision','Recall','F1','ROC AUC']} rows={results.map(([,v])=>[v.display_name,pct(v.accuracy),v.split,num(v.num_samples),pct(v.precision),pct(v.recall),pct(v.f1_score),pct(v.roc_auc)])}/><small className="muted">Positive classes: Open for eyes and Yawn for faces.</small></Card>
    <Card><h2>Infrared vs. RGB images</h2><p className="muted">Eye classifiers trained on MRL infrared crops transfer differently to Yawn-Eye color images.</p><Table headers={['Model','MRL accuracy','RGB accuracy','RGB images','RGB F1']} rows={results.filter(([,v])=>v.cross_domain_rgb).map(([,v])=>[v.display_name,pct(v.accuracy),pct(v.cross_domain_rgb.accuracy),num(v.cross_domain_rgb.num_samples),pct(v.cross_domain_rgb.f1_score)])}/></Card>
    <Card><div className="tabs"><button className={tab==='details'?'selected':''} onClick={()=>setTab('details')}>Model details</button><button className={tab==='roc'?'selected':''} onClick={()=>setTab('roc')}>ROC & comparison</button></div>
      {tab==='details'?<><Select label="Inspect model" value={selected} onChange={setSelected} options={results.map(([k,v])=>[k,v.display_name])}/><p className="muted">{num(r.parameters)} parameters · {num(r.train_samples_used)} training images · {Math.round(r.training_seconds||0)} seconds training</p><div className="equal-columns"><Plot data={data} file={'cm_'+selected+'.png'} caption="Confusion matrix"/><Plot data={data} file={'history_'+selected+'.png'} caption="Training & validation"/></div><h2>Grad-CAM</h2><Plot data={data} file={'gradcam_'+selected+'.png'} caption="Warm colors highlight regions influencing the prediction."/></>:<><LineChart series={series} xTitle="False positive rate (%)" yTitle="True positive rate (%)" linear height={350}/><Plot data={data} file="model_comparison.png" caption="Eye classifiers on the MRL test set"/></>}
    </Card>
  </>
}
function Datasets({data,setData}){
  const [key,setKey]=useState('mrl_eye'),[busy,setBusy]=useState(false),[error,setError]=useState('')
  const d=data.datasets?.[key]||{},prefix=key==='mrl_eye'?'mrl':'yawn'
  async function rescan(){setBusy(true);setError('');try{setData(await request('/api/datasets/rescan',{method:'POST'}))}catch(e){setError(e.message)}finally{setBusy(false)}}
  return <><div className="section-head"><p className="intro">Cached dataset inventory and sample images.</p><button className="secondary" onClick={rescan} disabled={busy}>{busy?'Rescanning…':'Rescan datasets ↻'}</button></div>{error&&<Notice error>{error}</Notice>}
    <Card><div className="tabs"><button className={key==='mrl_eye'?'selected':''} onClick={()=>setKey('mrl_eye')}>MRL Eye</button><button className={key==='yawn_eye'?'selected':''} onClick={()=>setKey('yawn_eye')}>Yawn-Eye</button></div>
      {!data.local_datasets?.[key]&&<Notice>Local dataset files are missing. Showing the original saved inventory.</Notice>}
      <div className="stats"><Stat label="Total images" value={num(d.total_images)} detail={key==='mrl_eye'?num(d.unique_subjects)+' subjects':'RGB images'}/>{Object.entries(d.class_counts||{}).map(([k,v])=><Stat key={k} label={k} value={num(v)} detail="Stored count"/>)}</div>
      <p className="muted">{key==='mrl_eye'?'The original splits shared subjects; GroupShuffleSplit separates subjects for training. Original train/test overlap: '+(d.presplit_subject_overlap_train_test??'—')+'.':'Yawn classification uses the provided test folder. Subject separation is unverified.'}</p>
      <Plot data={data} file={prefix+'_samples.png'} caption="Dataset examples"/>
      <details><summary>Class distribution and original splits</summary><Table headers={['Split',...Object.keys(d.class_counts||{})]} rows={Object.entries(d.raw_split_counts||{}).map(([k,v])=>[k,...Object.keys(d.class_counts||{}).map(c=>num(v[c]))])}/><Plot data={data} file={prefix+'_class_distribution.png'} caption="Class distribution"/></details>
    </Card></>
}
function About(){
  const [team,setTeam]=useState(()=>{try{return JSON.parse(sessionStorage.getItem('driveaware-team')||'[]')}catch{return []}})
  const [saved,setSaved]=useState(false)
  const steps=[['Capture','Read webcam frames or timestamped video samples.'],['Locate','MediaPipe finds one face; OpenCV Haar cascades provide fallback.'],['Prepare','Two 96 × 96 CLAHE grayscale eye crops and a 128 × 128 padded RGB face.'],['Classify','Custom CNN or MobileNetV2 estimates eye state; Yawn CNN detects yawns.'],['Check geometry','EAR and MAR refine predictions when landmarks are available.'],['Measure time','Track continuous closure, sustained yawning and PERCLOS.'],['Alert','Show warning or drowsy status and play optional audio with cooldown.']]
  return <><Card><h2>How DriveAware works</h2><p className="intro">A university computer vision project combining CNN predictions with timing rules. Not validated for use on the road.</p><ol className="steps">{steps.map(([a,b])=><li key={a}><strong>{a}</strong><p>{b}</p></li>)}</ol><details><summary>Default rules and tools</summary><p>Eye closure: Warning 0.9 s, Drowsy 1.8 s. Yawning: 1.2 s and 2.6 s. PERCLOS uses a 15 s window after 5 s of observations, at 30% and 50%. Risk is a heuristic from 0 to 100.</p><p>TensorFlow / Keras · MediaPipe · OpenCV · scikit-learn · NumPy · pandas · FastAPI · React</p></details></Card>
    <Card><div className="section-head"><h2>Project team</h2><button className="secondary" onClick={()=>{setTeam(t=>[...t,{name:'',role:'',id:''}]);setSaved(false)}}>+ Add member</button></div>
      {team.length?<div className="team">{team.map((member,i)=><div className="team-row" key={i}>{[['name','Name'],['role','Role'],['id','Student ID']].map(([k,label])=><label className="field" key={k}>{label}<input value={member[k]} onChange={e=>{setTeam(t=>t.map((m,j)=>i===j?{...m,[k]:e.target.value}:m));setSaved(false)}}/></label>)}<button className="secondary" onClick={()=>{setTeam(t=>t.filter((_,j)=>j!==i));setSaved(false)}}>Remove</button></div>)}</div>:<p className="muted">Add your team members for this browser session.</p>}
      <button onClick={()=>{sessionStorage.setItem('driveaware-team',JSON.stringify(team));setSaved(true)}}>Save team</button>{saved&&<small className="save-message">Saved for this session.</small>}
    </Card></>
}
function App(){
  const [page,setPage]=useState(()=>pages.some(p=>p[0]===location.hash.slice(1))?location.hash.slice(1):'home'),[data,setData]=useState(null),[error,setError]=useState('')
  async function load(){setError('');try{setData(await request('/api/info'))}catch(e){setError('Could not connect to FastAPI. Start the backend and retry. '+e.message)}}
  useEffect(()=>{load();const change=()=>setPage(pages.some(p=>p[0]===location.hash.slice(1))?location.hash.slice(1):'home');window.addEventListener('hashchange',change);return()=>window.removeEventListener('hashchange',change)},[])
  const go=p=>{location.hash=p;setPage(p);window.scrollTo({top:0,behavior:'instant'})}
  return <div className="layout"><aside><div className="brand"><img src="/static/mark.svg" alt=""/><div>DriveAware <b>AI</b><small>Driver monitoring</small></div></div><nav><span className="nav-heading">WORKSPACE</span>{pages.slice(0,3).map(([k,label,icon])=><button key={k} className={page===k?'active':''} onClick={()=>go(k)}><span>{icon}</span>{label}</button>)}<span className="nav-heading">RESEARCH</span>{pages.slice(3).map(([k,label,icon])=><button key={k} className={page===k?'active':''} onClick={()=>go(k)}><span>{icon}</span>{label}</button>)}</nav><div className="aside-footer"><span className="dot"/> Local processing</div></aside>
    <main><header><div><span className="breadcrumb">DriveAware / {pages.find(p=>p[0]===page)?.[1]}</span><h1>{pages.find(p=>p[0]===page)?.[1]}</h1></div>{data&&<span className={'pill '+(Object.values(data.components).every(Boolean)?'ok':'bad')}>{Object.values(data.components).every(Boolean)?'Models ready':'Check model files'}</span>}</header>
      {error?<Card><Notice error>{error}</Notice><button onClick={load}>Retry</button></Card>:!data?<Card><p>Loading project information…</p></Card>:page==='home'?<Overview data={data} go={go}/>:page==='live'?<Live data={data} go={go}/>:page==='video'?<VideoAnalysis data={data}/>:page==='models'?<Performance data={data}/>:page==='datasets'?<Datasets data={data} setData={setData}/>:<About/>}
      <footer>DriveAware AI · University project · Not for on-road use</footer>
    </main></div>
}
createRoot(document.getElementById('root')).render(<App/>)
