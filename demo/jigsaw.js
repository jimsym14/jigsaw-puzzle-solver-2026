(() => {
  // [shuffled source cell, solved destination cell, clockwise quarter turns]
  // Derived by matching the actual Stage 1 and Stage 3 I2 image crops.
  const mapping = [[0,0,2],[1,7,1],[2,6,2],[3,9,0],[4,11,1],[5,3,3],[6,5,2],[7,2,3],[8,4,0],[9,10,1],[10,1,1],[11,8,2]];
  const pieces = document.querySelector('#pieces');
  const board = document.querySelector('#board');
  const status = document.querySelector('#status');
  const replay = document.querySelector('#replay');
  mapping.forEach(([source,destination,turn],i) => {
    const sr=Math.floor(source/4),sc=source%4,dr=Math.floor(destination/4),dc=destination%4;
    const tile=document.createElement('span');tile.className='piece';
    tile.style.left=`${sc*25}%`;tile.style.top=`${sr*100/3}%`;
    tile.style.setProperty('--sx',`${sc*100/3}%`);tile.style.setProperty('--sy',`${sr*50}%`);
    tile.style.setProperty('--dx',`${(dc-sc)*100}%`);tile.style.setProperty('--dy',`${(dr-sr)*100}%`);
    tile.style.setProperty('--turn',`${turn*90}deg`);tile.style.setProperty('--delay',`${(i*53)%460}ms`);pieces.append(tile);
  });
  let timer;
  function solve(){clearTimeout(timer);board.classList.remove('solved');status.textContent='Stage 3 · edge and image features matched';requestAnimationFrame(()=>requestAnimationFrame(()=>board.classList.add('solved')));timer=setTimeout(()=>status.textContent='I2 · 3 × 4 · 12 / 12 reconstructed',1650);}
  replay.addEventListener('click',solve);
  if(!matchMedia('(prefers-reduced-motion: reduce)').matches){const observer=new IntersectionObserver(entries=>{if(entries.some(e=>e.isIntersecting)){solve();observer.disconnect();}},{threshold:.45});observer.observe(board);}else{board.classList.add('solved');status.textContent='I2 · 3 × 4 · 12 / 12 reconstructed';}
})();
