```{=html}
<style>
  .assistant-demo { margin: 1.25rem 0 1.75rem; }
  .assistant-demo .demo-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 16px;
  }
  .assistant-demo .demo-panel {
    display: flex;
    flex-direction: column;
    overflow: hidden;
    border: 1px solid rgba(242, 251, 247, 0.14);
    border-radius: 16px;
    background: #0d2a21;
  }
  .assistant-demo .demo-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 10px 14px;
    background: #103b2f;
    border-bottom: 1px solid rgba(242, 251, 247, 0.1);
  }
  .assistant-demo .demo-title { font-weight: 600; color: #f5fbf8; }
  .assistant-demo .demo-chip {
    padding: 2px 9px;
    border: 1px solid rgba(114, 216, 173, 0.45);
    border-radius: 999px;
    color: #72d8ad;
    font-size: 0.74rem;
    white-space: nowrap;
  }
  .assistant-demo .demo-chat {
    display: flex;
    flex: 1;
    flex-direction: column;
    gap: 10px;
    padding: 14px;
    font-size: 0.92rem;
    line-height: 1.45;
  }
  .assistant-demo .msg { max-width: 94%; padding: 9px 12px; border-radius: 14px; }
  .assistant-demo .msg-who {
    display: block;
    margin-bottom: 3px;
    font-size: 0.68rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    opacity: 0.75;
  }
  .assistant-demo .msg-user {
    align-self: flex-end;
    border-bottom-right-radius: 4px;
    background: #d7b56d;
    color: #1b1b1b;
  }
  .assistant-demo .msg-bot {
    align-self: flex-start;
    border-bottom-left-radius: 4px;
    background: #1d4a3c;
    color: #f5fbf8;
  }
  .assistant-demo .msg-step {
    align-self: flex-start;
    color: rgba(242, 251, 247, 0.7);
    font-size: 0.8rem;
    font-style: italic;
  }
  .assistant-demo .msg-step b { color: #72d8ad; font-style: normal; }
  .assistant-demo .cite { color: #72d8ad; font-weight: 600; }
  .assistant-demo .lbl { color: #efd99f; font-weight: 700; }
  .assistant-demo .line { display: block; }
  .assistant-demo .line + .line { margin-top: 5px; }
  .assistant-demo .demo-foot {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-top: 10px;
    color: rgba(242, 251, 247, 0.7);
    font-size: 0.82rem;
  }
  .assistant-demo .demo-replay {
    padding: 4px 14px;
    border: 1px solid rgba(114, 216, 173, 0.5);
    border-radius: 999px;
    background: transparent;
    color: #72d8ad;
    font-size: 0.85rem;
    cursor: pointer;
  }
  .assistant-demo .demo-replay:hover { background: rgba(114, 216, 173, 0.12); }
  .assistant-demo .demo-replay:focus-visible { outline: 2px solid #72d8ad; outline-offset: 2px; }
  .assistant-demo.is-playing [data-seq]:not(.shown) { visibility: hidden; }
  .assistant-demo.is-playing .tk { opacity: 0; }
  .assistant-demo.is-playing .tk.on { opacity: 1; transition: opacity 0.12s; }
</style>

<div class="assistant-demo" id="assistant-demo" role="group" aria-label="Demo of the finished RAG and LoRA assistants">
  <div class="demo-grid">
    <div class="demo-panel">
      <div class="demo-head">
        <span class="demo-title">RAG assistant</span>
        <span class="demo-chip">looks up the handbook</span>
      </div>
      <div class="demo-chat">
        <div class="msg msg-user" data-seq="char"><span class="msg-who">Student</span>When and where are the instructor's office hours?</div>
        <div class="msg-step" data-seq="word">Searching the course handbook… found section <b>Office hours</b></div>
        <div class="msg msg-bot" data-seq="word"><span class="msg-who">Assistant</span>Dr. Samer holds office hours on Mondays from 13:00 to 15:00 in Engineering Building room C-318. <span class="cite">[Source: Office hours]</span></div>
      </div>
    </div>

    <div class="demo-panel">
      <div class="demo-head">
        <span class="demo-title">LoRA assistant</span>
        <span class="demo-chip">learned answer style</span>
      </div>
      <div class="demo-chat">
        <div class="msg msg-user" data-seq="char"><span class="msg-who">Student</span>Why can adding many irrelevant features hurt a model?</div>
        <div class="msg-step" data-seq="word">Answering with LoRA adapter <b>course-tutor</b>, no documents</div>
        <div class="msg msg-bot" data-seq="word"><span class="msg-who">Assistant</span><span class="line"><span class="lbl">HINT:</span> Picture a model searching for a pattern when most of its inputs are random noise.</span><span class="line"><span class="lbl">PRINCIPLE:</span> Each extra feature gives the model more freedom to fit noise in the training data. Variance grows, and the gap between training and validation performance widens.</span><span class="line"><span class="lbl">CHECK:</span> Add ten columns of random numbers to a dataset, retrain, and compare validation accuracy before and after.</span></div>
      </div>
    </div>
  </div>

  <div class="demo-foot">
    <span>Illustrative answers. When you run the lab, your model's wording will differ.</span>
    <button type="button" class="demo-replay">Replay demo</button>
  </div>
</div>

<script>
(function () {
  var root = document.getElementById("assistant-demo");
  if (!root) return;

  var steps = Array.prototype.slice.call(root.querySelectorAll("[data-seq]"));
  var speed = { char: 26, word: 60 };
  var pause = 550;
  var runId = 0;

  // Wrap each character or word of the step's text in a span we can reveal.
  function tokenize(el, mode) {
    var walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
    var textNodes = [];
    while (walker.nextNode()) {
      var node = walker.currentNode;
      if (!node.parentNode.closest(".msg-who")) textNodes.push(node);
    }
    var tokens = [];
    textNodes.forEach(function (node) {
      var parts = mode === "char" ? node.textContent.split("") : node.textContent.split(/(\s+)/);
      var frag = document.createDocumentFragment();
      parts.forEach(function (part) {
        if (!part) return;
        if (mode === "word" && /^\s+$/.test(part)) {
          frag.appendChild(document.createTextNode(part));
          return;
        }
        var span = document.createElement("span");
        span.className = "tk";
        span.textContent = part;
        frag.appendChild(span);
        tokens.push(span);
      });
      node.parentNode.replaceChild(frag, node);
    });
    return tokens;
  }

  steps.forEach(function (el) { el._tokens = tokenize(el, el.dataset.seq); });

  function wait(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }

  async function play() {
    var id = ++runId;
    root.classList.add("is-playing");
    steps.forEach(function (el) {
      el.classList.remove("shown");
      el._tokens.forEach(function (t) { t.classList.remove("on"); });
    });
    await wait(300);
    for (var i = 0; i < steps.length; i++) {
      var el = steps[i];
      if (id !== runId) return;
      el.classList.add("shown");
      for (var j = 0; j < el._tokens.length; j++) {
        if (id !== runId) return;
        el._tokens[j].classList.add("on");
        await wait(speed[el.dataset.seq]);
      }
      await wait(pause);
    }
    if (id === runId) root.classList.remove("is-playing");
  }

  root.querySelector(".demo-replay").addEventListener("click", play);

  var reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduceMotion || !("IntersectionObserver" in window)) return;

  root.classList.add("is-playing");
  var observer = new IntersectionObserver(function (entries) {
    if (entries[0].isIntersecting) {
      observer.disconnect();
      play();
    }
  }, { threshold: 0.35 });
  observer.observe(root);
})();
</script>
```
