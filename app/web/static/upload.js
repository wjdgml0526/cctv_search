// 영상 올리기: 8MB 조각으로 차례로 보내고, 끊기면 서버가 알려 준 받은 양부터 이어 보낸다.
// 같은 이름의 .smi를 같이 고르면 영상보다 먼저 보낸다. 파일은 한 번에 하나씩 올린다.
(() => {
  const CHUNK = 8 * 1024 * 1024;
  const RETRIES = 20;
  const input = document.getElementById("upload-input");
  const list = document.getElementById("upload-list");
  if (!input || !list) return;
  let busy = 0;

  const stem = (name) => name.replace(/\.[^.]+$/, "").toLowerCase();
  const isSmi = (f) => /\.smi$/i.test(f.name);
  const mb = (n) => `${Math.round(n / 1e6).toLocaleString()}MB`;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  function row(name) {
    const li = document.createElement("li");
    li.className = "up";
    const top = document.createElement("div");
    top.className = "up-top";
    const title = document.createElement("strong");
    title.textContent = name;
    const msg = document.createElement("span");
    msg.className = "up-msg hint";
    top.append(title, msg);
    const bar = document.createElement("div");
    bar.className = "up-bar";
    const fill = document.createElement("div");
    bar.append(fill);
    li.append(top, bar);
    list.append(li);
    return {
      li,
      say: (text) => (msg.textContent = text),
      fill: (ratio) => (fill.style.width = `${Math.min(100, ratio * 100).toFixed(1)}%`),
    };
  }

  // 연결이 끊기거나 서버 오류(5xx)면 기다렸다 다시 보낸다. 409(받은 양이 다름)는 그대로 돌려준다.
  async function send(url, opts, view) {
    for (let i = 0; ; i++) {
      try {
        const r = await fetch(url, opts);
        if (r.status < 500) return r;
      } catch (e) {
        if (i >= RETRIES) throw new Error("연결이 끊겨 멈췄습니다. 같은 파일을 다시 고르면 이어 올립니다.");
      }
      if (i >= RETRIES) throw new Error("서버 오류로 멈췄습니다. 같은 파일을 다시 고르면 이어 올립니다.");
      view.say(`연결이 끊겨 다시 시도하는 중 (${i + 1}/${RETRIES})`);
      await sleep(Math.min(30000, 1000 * 2 ** i));
    }
  }

  async function detail(r) {
    try {
      const body = await r.json();
      return body.detail || body.error || r.statusText;
    } catch {
      return r.statusText;
    }
  }

  async function upload(video, smi, view) {
    const meta = { name: video.name, size: video.size, last_modified: video.lastModified, smi_name: smi ? smi.name : null };
    let r = await send("/uploads", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(meta) }, view);
    if (!r.ok) throw new Error(await detail(r));
    let s = await r.json();
    if (s.offset > 0) view.say(`이어 올리는 중: ${mb(s.offset)}부터`);
    if (smi && !s.smi_received) {
      r = await send(`/uploads/${s.id}/smi`, { method: "PUT", body: smi }, view);
      if (!r.ok) throw new Error(await detail(r));
    }
    while (s.status === "uploading" && s.offset < video.size) {
      const offset = s.offset;
      r = await send(`/uploads/${s.id}?offset=${offset}`, { method: "PUT", body: video.slice(offset, offset + CHUNK) }, view);
      if (r.status !== 200 && r.status !== 409) throw new Error(await detail(r));
      s = await r.json();
      if (r.status === 409 && s.error) throw new Error(s.error);
      view.fill(s.offset / video.size);
      view.say(`${mb(s.offset)} / ${mb(video.size)}`);
    }
  }

  async function run(files) {
    const smis = new Map(files.filter(isSmi).map((f) => [stem(f.name), f]));
    const videos = files.filter((f) => !isSmi(f));
    const used = new Set();
    const jobs = videos.map((v) => {
      const smi = smis.get(stem(v.name));
      if (smi) used.add(smi);
      return { video: v, smi, view: row(smi ? `${v.name} + ${smi.name}` : v.name) };
    });
    for (const f of smis.values()) {
      if (used.has(f)) continue;
      const view = row(f.name);
      view.li.classList.add("up-error");
      view.say("이름이 같은 영상이 없어 올리지 않았습니다");
    }
    jobs.forEach((j) => j.view.say("차례 기다림"));
    busy++;
    let done = 0;
    for (const j of jobs) {
      j.view.say("올리는 중");
      try {
        await upload(j.video, j.smi, j.view);
        j.view.fill(1);
        j.view.li.classList.add("up-done");
        j.view.say("다 올렸습니다 · 전처리에 넣습니다");
        done++;
      } catch (e) {
        j.view.li.classList.add("up-error");
        j.view.say(e.message);
      }
    }
    busy--;
    if (done && window.htmx) htmx.ajax("GET", "/videos/table", { target: "#videos", swap: "outerHTML" });
  }

  input.addEventListener("change", () => {
    const files = [...input.files];
    input.value = ""; // 같은 파일을 다시 골라도 change가 일어나게
    if (files.length) run(files);
  });
  window.addEventListener("beforeunload", (e) => {
    if (busy) e.preventDefault(); // 올리는 중에 페이지를 떠나면 묻는다
  });
})();
