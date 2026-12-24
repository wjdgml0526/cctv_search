// 사진 크게 보기: a.zoom을 누르면 화면 위에 창을 띄우고, 같은 목록([data-photos]) 안에서 옆으로 넘긴다.
// 진행 화면의 목록은 3초마다 통째로 바뀌므로 창은 body에 두고, 넘길 때마다 지금 화면의 목록을 다시 읽는다.
(() => {
  const box = document.createElement("dialog");
  box.className = "viewer";
  box.setAttribute("aria-label", "사진 크게 보기");
  box.innerHTML = `
    <div class="viewer-in">
      <div class="viewer-photo">
        <img alt="장면 사진">
        <button type="button" class="viewer-prev" aria-label="이전 장면">‹</button>
        <button type="button" class="viewer-next" aria-label="다음 장면">›</button>
      </div>
      <aside>
        <div class="viewer-top"><span class="viewer-pos"></span><button type="button" class="viewer-close" aria-label="닫기">✕</button></div>
        <div class="viewer-info"></div>
      </aside>
    </div>`;
  document.body.append(box);
  const $ = (sel) => box.querySelector(sel);
  const img = $("img"), info = $(".viewer-info"), prev = $(".viewer-prev"), next = $(".viewer-next");
  let group = "", list = [], now = "", changed = false;

  // 목록이 사라졌거나(질문 카드가 닫힘) 보던 장면이 빠졌으면 마지막으로 읽은 목록을 쓴다
  function refresh() {
    const el = document.querySelector(`[data-photos="${group}"]`);
    const got = el ? [...el.querySelectorAll("a.zoom")].map((a) => a.getAttribute("href")) : [];
    if (got.includes(now)) list = got;
    const at = list.indexOf(now);
    $(".viewer-pos").textContent = `${at + 1} / ${list.length}`;
    // disabled로 하면 누른 단추가 초점을 잃어 방향키가 안 먹을 수 있다
    prev.setAttribute("aria-disabled", at <= 0);
    next.setAttribute("aria-disabled", at >= list.length - 1);
    return at;
  }

  async function loadInfo() {
    const url = now;
    let html = '<p class="swhy">정보를 불러오지 못했습니다.</p>';
    try {
      const r = await fetch(`${url}/info`);
      if (r.ok) html = await r.text();
    } catch { /* 연결이 끊겼다 */ }
    if (url !== now || !box.open) return; // 그새 넘겼거나 닫았다
    info.innerHTML = html;
    htmx.process(info);
  }

  function show(url) {
    now = url;
    img.src = url;
    info.replaceChildren();
    const at = refresh();
    for (const near of [list[at + 1], list[at - 1]]) if (near) new Image().src = near;
    loadInfo();
  }

  function move(step) {
    const to = list[refresh() + step];
    if (to) show(to);
  }

  document.addEventListener("click", (e) => {
    const a = e.target.closest("a.zoom");
    if (!a || e.ctrlKey || e.metaKey || e.shiftKey) return; // 새 탭으로 열기는 그대로 둔다
    e.preventDefault();
    group = a.closest("[data-photos]").dataset.photos;
    list = [a.getAttribute("href")];
    box.showModal();
    show(list[0]);
  });
  prev.addEventListener("click", () => move(-1));
  next.addEventListener("click", () => move(1));
  $(".viewer-close").addEventListener("click", () => box.close());
  box.addEventListener("click", (e) => { if (e.target === box) box.close(); }); // 바깥 클릭
  document.addEventListener("keydown", (e) => {
    if (!box.open || e.altKey || e.ctrlKey || e.metaKey || e.target.closest?.("video")) return; // 재생기에서는 방향키가 재생 위치다
    const step = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (!step) return;
    e.preventDefault();
    move(step);
  });
  document.addEventListener("htmx:afterSwap", () => { if (box.open) refresh(); });

  // "이 장면이 맞아요": 창을 닫지 않고 보낸다
  info.addEventListener("submit", async (e) => {
    e.preventDefault();
    const url = now, button = e.target.querySelector("button");
    button.disabled = true;
    let ok = false;
    try {
      const r = await fetch(e.target.action, { method: "POST", redirect: "manual" });
      ok = r.type === "opaqueredirect"; // 잘 되면 서버가 검색 화면으로 넘긴다
    } catch { /* 연결이 끊겼다 */ }
    if (ok) changed = true;
    if (url !== now || !box.open) return;
    if (ok) return loadInfo();
    button.disabled = false;
    button.textContent = "저장하지 못했습니다. 다시 누르기";
  });

  box.addEventListener("close", () => {
    info.replaceChildren(); // 재생 중인 영상을 멈춘다
    img.removeAttribute("src");
    // 확인 표시를 목록에도 반영한다. 질문에 답을 쓰던 중이면 지워지지 않게 그대로 둔다
    if (changed && ![...document.querySelectorAll("textarea")].some((t) => t.value)) location.reload();
  });
})();
