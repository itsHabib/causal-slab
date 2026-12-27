/* engine-client.js (<=4KB; 0 solvers) */
(()=>{
"use strict";
const $=i=>document.getElementById(i),T=(i,v)=>{$(i).textContent=v;},J=o=>JSON.stringify(o,null,2),U=n=>"$"+Math.round(n).toLocaleString()+"/mo";
const uIn=$("apiUrl"),kIn=$("apiKey"),sSel=$("scenSel"),pSel=$("provSel"),cSc=$("calcScale"),cPr=$("calcProv");
let api=(new URLSearchParams(location.search).get("api")||"").replace(/\/+$/,""),fix,sid="";
if(api)uIn.value=api;
const msg=(t,e)=>{T("cStatus",t);$("cStatus").className=e?"banner err":"banner";};
const mode=on=>{T("modeBadge",on?"LIVE: "+api:"STATIC PREVIEW");$("modeBadge").className=on?"pill live":"pill";};
const qUp=q=>{
 if(!q)return;
 const r=q.remaining_today,L=q.limit_per_day||250,p=Math.max(0,Math.min(100,Math.round(r/L*100)));
 T("quotaBadge",`${r}/${L} (${q.tier})`);T("quotaPct",p+"%");$("quotaFill").style.width=p+"%";
};
const showCalc=d=>{
 if(!d)return;
 T("cStateless",U(d.stateless_monthly_usd));T("cNaive",U(d.naive_repack_monthly_usd));T("cEcs",U(d.ecs_slab_monthly_usd));
 T("cSaved",`${U(d.monthly_savings_vs_stateless_usd)} (${d.cost_reduction_vs_stateless_pct}%)`);
 T("cSavedNaive",`${U(d.monthly_savings_vs_naive_usd)} (${d.cost_reduction_vs_naive_pct}%)`);
 const r=d.reference_ttft_t4_granite_3b||{};
 T("cTtft",`${r.ecs_slab_median_ttft_ms||500} ms (${r.ttft_speedup_vs_naive_x||4.51}x)`);
};
const show=(g,c)=>{
 T("rawBox",J(c));qUp(c.quota||(g&&g.quota));
 if(c.error){T("compiledBox",J(c));return msg(`HTTP ${c.http_status||402} ${c.error}: ${c.detail||""}`,1);}
 const s=c.slab_telemetry||{},n=(g&&g.native_kernel)||{};
 T("stReuse",(s.kv_block_reuse_pct??"-")+"%");T("stPrompt",`${s.cached_tokens||0}/${s.prompt_tokens||0}`);
 T("stValid",(c.valid_claim_ids||[]).length);T("stStale",(c.stale_claim_ids||[]).length);
 T("stKernel",n.stale_cone_ns!=null?n.stale_cone_ns+" ns":"native-c");T("stTier",c.tier||"trial");
 T("compiledBox",J(c.compiled_payload||c.capsule||c.wave_batches||c.kv_plan||c));
};
const call=(m,p,b)=>{
 api=uIn.value.trim().replace(/\/+$/,"");
 if(!api)return Promise.resolve(null);
 const h={"Content-Type":"application/json"},k=kIn.value.trim();if(k)h["X-API-Key"]=k;
 return fetch(api+p,{method:m,headers:h,body:b?J(b):void 0})
  .then(r=>r.json().then(j=>(j.http_status=r.status,mode(1),j)))
  .catch(e=>(mode(0),msg(`Offline (${e.message})`,1),null));
};
const runCalc=()=>{
 const[a,b]=cSc.value.split("_"),pr=cPr.value;
 call("GET",`/v1/pricing/estimate?turns_per_day=${a}&tokens_per_turn=${b}&provider=${pr}`).then(j=>showCalc(j||(fix&&fix.calculator[cSc.value+"_"+pr])));
};
cSc.onchange=cPr.onchange=runCalc;
$("issueBtn").onclick=()=>call("POST","/v1/auth/trial-key",{}).then(j=>{
 if(!j){kIn.value=fix.sample_trial_key;qUp(fix.sample_quota);return msg("Preview key.");}
 if(j.api_key){kIn.value=j.api_key;sid="";}
 qUp({tier:j.tier||"trial",limit_per_day:j.daily_limit||250,remaining_today:j.remaining_today||0});
 msg(j.error?j.detail:"Key "+j.api_key.slice(0,14)+"...");
});
const turn=async()=>{
 const sc=fix.scenarios[+sSel.value],pr=pSel.value;
 if(!uIn.value.trim()){show(sc.ingest_response,sc.compiled[pr]);return msg(sc.title);}
 if(!sid){const s=await call("POST","/v1/slabs",{page_size:64});if(!s||s.error)return show(0,s||{error:"err"});sid=s.slab_id;}
 const g=await call("POST",`/v1/slabs/${sid}/ingest`,sc.ingest_request);if(!g||g.error)return show(0,g||{error:"err"});
 const c=await call("POST",`/v1/slabs/${sid}/compile`,{provider:pr,query:sc.query});if(c)show(g,c);
};
$("compileBtn").onclick=sSel.onchange=pSel.onchange=turn;
[["specBtn","speculative-plan","speculative"],["handBtn","handover","handover"],["kvBtn","kv-plan","kv"]]
 .forEach(([i,e,k])=>{$(i).onclick=()=>call("POST",`/v1/slabs/${sid||"p"}/${e}`,{}).then(j=>show(0,j||fix.pro_gates[k]));});
fetch("commercial_preview_fixture.json").then(r=>r.json()).then(d=>{
 fix=d;T("metaKernel",d.kernel_label);d.scenarios.forEach((s,i)=>sSel.add(new Option(s.title,i)));
 mode(!!api);runCalc();show(d.scenarios[0].ingest_response,d.scenarios[0].compiled.anthropic);
}).catch(e=>msg(e.message,1));
})();
