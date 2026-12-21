const input = document.querySelector('input');
const buttons = [...document.querySelectorAll('button')];
const rows = [...document.querySelectorAll('.row')];
const params = new URLSearchParams(location.search);
let category = params.get('category') || '';
input.value = params.get('q') || '';
function filter() {
  const query = input.value.trim().toLowerCase();
  let count = 0;
  for (const row of rows) {
    row.hidden = !!((category && row.dataset.category !== category) ||
      !row.innerText.toLowerCase().includes(query) && !row.dataset.tags.toLowerCase().includes(query));
    if (!row.hidden) count++;
  }
  for (const button of buttons) button.setAttribute('aria-pressed',button.value === category);
  document.querySelector('#empty').hidden = count > 0;
  const url = new URL(location.href);
  for (const [key, value] of [['q',query],['category',category]]) {
    if(value) url.searchParams.set(key,value);
    else url.searchParams.delete(key);
  }
  history.replaceState(null,'',url);
}
buttons.forEach(button => button.onclick = () => {category=button.value;filter()});
input.oninput = filter;
filter();
