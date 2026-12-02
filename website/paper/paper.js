(() => {
  const btn = document.getElementById('lang-toggle');
  if (btn) {
    btn.addEventListener('click', () => {
      const zh = document.body.classList.toggle('l-zh');
      document.body.classList.toggle('l-en', !zh);
      btn.textContent = zh ? 'EN' : '中文';
    });
  }
  document.querySelectorAll('figure img').forEach((img) => {
    img.addEventListener('click', () => {
      const box = document.createElement('div');
      box.className = 'lightbox';
      const clone = document.createElement('img');
      clone.src = img.src;
      clone.alt = img.alt;
      box.appendChild(clone);
      const close = () => box.remove();
      box.addEventListener('click', close);
      const onKey = (e) => { if (e.key === 'Escape') { close(); window.removeEventListener('keydown', onKey); } };
      window.addEventListener('keydown', onKey);
      document.body.appendChild(box);
    });
  });
  const copyBtn = document.getElementById('copy-bibtex');
  const bib = document.getElementById('bibtex');
  if (copyBtn && bib) {
    copyBtn.addEventListener('click', () => {
      navigator.clipboard.writeText(bib.textContent).then(() => {
        copyBtn.textContent = 'Copied';
        setTimeout(() => { copyBtn.textContent = 'Copy'; }, 1600);
      });
    });
  }
})();
