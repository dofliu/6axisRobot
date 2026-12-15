(function(){
  var q=document.getElementById('q'),cards=[].slice.call(document.querySelectorAll('.card'));
  var empty=document.getElementById('empty'),chart=document.querySelector('.chart');
  function filter(){var s=q.value.trim().toLowerCase(),n=0;
    cards.forEach(function(c){var ok=!s||c.getAttribute('data-text').indexOf(s)>=0;c.hidden=!ok;if(ok)n++;});
    document.querySelectorAll('section.phase').forEach(function(sec){
      sec.hidden=!sec.querySelector('.card:not([hidden])');});
    empty.style.display=n?'none':'block';
    if(chart)chart.hidden=!!s;}
  q.addEventListener('input',filter);
  var dlg=document.getElementById('player'),vid=dlg.querySelector('video'),ttl=dlg.querySelector('.dt');
  if(typeof dlg.showModal!=='function')return;
  document.querySelectorAll('a[data-video]').forEach(function(a){a.addEventListener('click',function(ev){
    ev.preventDefault();vid.src=a.getAttribute('data-video');ttl.textContent=a.getAttribute('data-title');
    dlg.showModal();var p=vid.play();if(p&&p.catch)p.catch(function(){});});});
  function close(){vid.pause();vid.removeAttribute('src');vid.load();}
  dlg.addEventListener('close',close);
  dlg.querySelector('button').addEventListener('click',function(){dlg.close();});
  dlg.addEventListener('click',function(ev){if(ev.target===dlg)dlg.close();});
})();
