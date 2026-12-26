import{B as e,D as r,F as l,G as p,v as d,w as g}from"/assets/chunk-j0wyrsmd.js";function u(t){let i=e.settingsMsg[t];if(!i)return"";return`<span class="inline-msg ${i.kind}">${d(i.text)}</span>`}function m(){let t=document.documentElement;return t.classList.contains("dark")||t.dataset.theme==="dark"?"dark":"light"}function h(){let t=e.snap?.settings;if(e.settingsTab==="appearance"){let i=m();return`
      <div class="settings-panel-head">
        <h3>Appearance</h3>
        <p class="muted">Choose the surface polarity for the Water console. Saved automatically in this browser.</p>
      </div>
      <div class="theme-choice-grid" role="group" aria-label="Theme">
        <button type="button" class="theme-choice-card ${i==="dark"?"active":""}" data-theme-choice="dark" aria-pressed="${i==="dark"}">
          <span class="theme-preview theme-preview-dark" aria-hidden="true">
            <span class="tp-rail"><i></i><i></i><i></i></span>
            <span class="tp-main"><span class="tp-bar"></span><span class="tp-body"></span></span>
          </span>
          <span class="theme-choice-meta">
            <strong>DARK</strong>
            <span class="mono muted">Charcoal ground, bronze hairlines</span>
          </span>
        </button>
        <button type="button" class="theme-choice-card ${i==="light"?"active":""}" data-theme-choice="light" aria-pressed="${i==="light"}">
          <span class="theme-preview theme-preview-light" aria-hidden="true">
            <span class="tp-rail"><i></i><i></i><i></i></span>
            <span class="tp-main"><span class="tp-bar"></span><span class="tp-body"></span></span>
          </span>
          <span class="theme-choice-meta">
            <strong>LIGHT</strong>
            <span class="mono muted">Paper ground, crisp ink contrast</span>
          </span>
        </button>
      </div>
    `}if(!t)return'<div class="muted mono" style="padding:12px 0;">Loading settings...</div>';if(e.settingsTab==="credentials")return`
      <div class="settings-panel-head">
        <h3>Credentials</h3>
        <p class="muted">Stored locally in <code>${d(t.env_path)}</code></p>
      </div>
      <div class="settings-status-row mono muted">
        <span>HF_TOKEN: <strong>${t.hf_token_configured?"set":"unset"}</strong></span>
        <span>PASSWORD: <strong>${t.password_configured?"set":"open"}</strong></span>
        <span>API_KEY: <strong>${t.api_key_configured?"set":"unset"}</strong></span>
      </div>
      <div class="field">
        <label for="s-hftok">HF_TOKEN</label>
        <input id="s-hftok" type="password" placeholder="leave blank to keep" autocomplete="off" />
      </div>
      <div class="field">
        <label for="s-pass">WATER_PASSWORD</label>
        <input id="s-pass" type="password" placeholder="leave blank to keep" autocomplete="off" />
      </div>
      <div class="field">
        <label for="s-apikey">WATER_API_KEY</label>
        <input id="s-apikey" type="password" placeholder="leave blank to keep" autocomplete="off" />
      </div>
      <div style="display:flex;align-items:center;gap:12px;margin-top:4px;">
        <button class="or-button" id="btn-save-secrets">Update Credentials</button>
        ${u("secrets")}
      </div>
    `;if(e.settingsTab==="network")return`
      <div class="settings-panel-head">
        <h3>Server Network ${g("Verifies the new address is free before switching, saves it to your local config, and redirects.")}</h3>
        <p class="muted">Configure the local HTTP and OpenAI-compatible API listener.</p>
      </div>
      <div class="grid2">
        <div class="field">
          <label for="s-host">Host</label>
          <input id="s-host" type="text" value="${d(t.host)}" />
        </div>
        <div class="field">
          <label for="s-port">Port</label>
          <input id="s-port" type="number" min="1" max="65535" value="${t.port}" />
        </div>
      </div>
      <div class="mono muted" style="font-size:11px;">Use 0.0.0.0 to accept connections from other machines on your network.</div>
      <div style="display:flex;align-items:center;gap:12px;margin-top:4px;">
        <button class="or-button" id="btn-save-server">Apply &amp; Rebind</button>
        ${u("server")}
      </div>
    `;return`
    <div class="settings-panel-head">
      <h3>Model Storage</h3>
      <p class="muted">Directories scanned for Water quants, DFlash-2 drafters, and BF16 base checkpoints.</p>
    </div>
    <div>
      ${t.model_dirs.map((i,s)=>`
        <div class="dir-row">
          <span class="dir-path">${d(i)}</span>
          <button class="text-action" data-rm-dir="${s}">Remove</button>
        </div>`).join("")}
    </div>
    <div style="display:flex;gap:8px;">
      <input id="s-add-dir" type="text" placeholder="/path/to/models" />
      <button class="or-button secondary sm" id="btn-add-dir">Add</button>
    </div>
    <label style="display:flex;align-items:flex-start;gap:8px;font-size:13px;cursor:pointer;">
      <input id="s-hfcache" type="checkbox" ${t.include_hf_cache?"checked":""} style="margin-top:3px;" />
      <span>
        Scan Hugging Face Hub cache
        <span class="mono muted" style="display:block;font-size:11px;word-break:break-all;">${d(t.hf_cache_path)}</span>
      </span>
    </label>
    <div class="field">
      <label for="s-out">Download &amp; Quantization Output Directory</label>
      <input id="s-out" type="text" value="${d(t.output_dir)}" />
    </div>
    <div style="display:flex;align-items:center;gap:12px;margin-top:4px;">
      <button class="or-button" id="btn-save-storage">Save Storage</button>
      ${u("storage")}
    </div>
  `}function f(){if(!e.showSettingsModal)return"";return`
    <dialog class="or-dialog settings-dialog" id="settings-dialog" open>
      <div class="settings-modal-shell">
        <aside class="settings-modal-nav">
          <div class="settings-modal-title">Settings</div>
          <button type="button" class="settings-nav-btn ${e.settingsTab==="storage"?"active":""}" data-stab="storage">Storage</button>
          <button type="button" class="settings-nav-btn ${e.settingsTab==="credentials"?"active":""}" data-stab="credentials">Credentials</button>
          <button type="button" class="settings-nav-btn ${e.settingsTab==="network"?"active":""}" data-stab="network">Network</button>
          <button type="button" class="settings-nav-btn ${e.settingsTab==="appearance"?"active":""}" data-stab="appearance">Appearance</button>
        </aside>
        <div class="settings-modal-body">
          <button type="button" class="modal-close-btn" id="settings-close" aria-label="Close settings">&times;</button>
          ${h()}
        </div>
      </div>
    </dialog>
  `}function k(){return`
    <div class="settings-page-center">
      <div class="settings-modal-shell inline">
        <aside class="settings-modal-nav">
          <div class="settings-modal-title">Settings</div>
          <button type="button" class="settings-nav-btn ${e.settingsTab==="storage"?"active":""}" data-stab="storage">Storage</button>
          <button type="button" class="settings-nav-btn ${e.settingsTab==="credentials"?"active":""}" data-stab="credentials">Credentials</button>
          <button type="button" class="settings-nav-btn ${e.settingsTab==="network"?"active":""}" data-stab="network">Network</button>
          <button type="button" class="settings-nav-btn ${e.settingsTab==="appearance"?"active":""}" data-stab="appearance">Appearance</button>
        </aside>
        <div class="settings-modal-body">
          ${h()}
        </div>
      </div>
    </div>
  `}function w(t){document.querySelectorAll("[data-stab]").forEach((s)=>{s.addEventListener("click",()=>{e.settingsTab=s.dataset.stab,r()},{signal:t})});let i=()=>{let s=m();document.querySelectorAll("[data-theme-choice]").forEach((n)=>{let a=n.dataset.themeChoice===s;n.classList.toggle("active",a),n.setAttribute("aria-pressed",String(a))})};document.querySelectorAll("[data-theme-choice]").forEach((s)=>{s.addEventListener("click",()=>{let n=s.dataset.themeChoice==="light"?"light":"dark",a=document.documentElement,o=window.OhRatsTheme;if(o)o.apply(n,!0);else{a.classList.toggle("dark",n==="dark"),a.dataset.theme=n;try{localStorage.setItem("theme",n)}catch{}}i()},{signal:t})}),window.addEventListener("ohrats:theme",i,{signal:t}),document.getElementById("settings-close")?.addEventListener("click",()=>{e.showSettingsModal=!1,r()},{signal:t}),document.querySelectorAll("[data-rm-dir]").forEach((s)=>{s.addEventListener("click",async()=>{let n=e.snap?.settings;if(!n)return;let a=parseInt(s.dataset.rmDir||"-1",10),o=n.model_dirs.filter((c,b)=>b!==a);await l("/api/v1/settings",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({model_dirs:o})}),await p(!0)},{signal:t})}),document.getElementById("btn-add-dir")?.addEventListener("click",async()=>{let s=e.snap?.settings;if(!s)return;let n=document.getElementById("s-add-dir").value.trim();if(!n)return;let a=Array.from(new Set([...s.model_dirs,n]));await l("/api/v1/settings",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({model_dirs:a})}),await p(!0)},{signal:t}),document.getElementById("btn-save-storage")?.addEventListener("click",async()=>{try{await l("/api/v1/settings",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({output_dir:document.getElementById("s-out").value.trim(),include_hf_cache:document.getElementById("s-hfcache").checked})}),e.settingsMsg.storage={text:"Saved and rescanned.",kind:"ok"},await p(!0)}catch(s){e.settingsMsg.storage={text:s.message,kind:"err"},r()}},{signal:t}),document.getElementById("btn-save-secrets")?.addEventListener("click",async()=>{let s={},n=document.getElementById("s-hftok").value.trim(),a=document.getElementById("s-pass").value.trim(),o=document.getElementById("s-apikey").value.trim();if(n)s.hf_token=n;if(a)s.password=a;if(o)s.api_key=o;try{await l("/api/v1/settings",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(s)}),e.settingsMsg.secrets={text:"Updated credentials.",kind:"ok"},await p()}catch(c){e.settingsMsg.secrets={text:c.message,kind:"err"},r()}},{signal:t}),document.getElementById("btn-save-server")?.addEventListener("click",async()=>{let s=document.getElementById("s-host").value.trim(),n=parseInt(document.getElementById("s-port").value,10);try{let a=await l("/api/v1/settings",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({host:s,port:n})});if(a.rebound&&a.port){let o=!a.host||a.host==="0.0.0.0"||a.host==="::"?window.location.hostname:a.host,c=`${window.location.protocol}//${o}:${a.port}${window.location.pathname}`;e.settingsMsg.server={text:`Rebinding to ${c}...`,kind:"ok"},r(),setTimeout(()=>{window.location.href=c},650)}else e.settingsMsg.server={text:"Address unchanged.",kind:"ok"},r()}catch(a){e.settingsMsg.server={text:a.message,kind:"err"},r()}},{signal:t})}
export{f as l,k as m,w as n};
