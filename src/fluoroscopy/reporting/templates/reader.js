const {rows, run} = JSON.parse(document.querySelector('#case-data').textContent);
const draftKey = 'fluoroscopy-review:' + run;
const editable = ['review_status','visibility','reviewer_findings','reviewer','review_date'];
const statusLine = document.querySelector('#save-state');
try {
  const saved = JSON.parse(localStorage.getItem(draftKey) || '{}');
  for (const row of rows) {
    for (const field of editable) {
      const value = saved[row.frame]?.[field];
      if (typeof value === 'string') row[field] = value;
    }
  }
} catch { statusLine.textContent = 'Browser storage unavailable. Export your work to keep a copy.'; }

function updateCount() {
  const reviewed = rows.filter(row => row.review_status === 'Reviewed').length;
  document.querySelector('#progress').textContent = reviewed + ' of ' + rows.length + ' frames reviewed';
}
function saveDraft() {
  try {
    localStorage.setItem(draftKey, JSON.stringify(Object.fromEntries(rows.map(row => [row.frame, row]))));
    statusLine.textContent = 'Draft saved in this browser.';
  } catch { statusLine.textContent = 'Draft could not be saved. Export your work before closing.'; }
  updateCount();
}
const fields = [
  ['reviewer','Reviewer','text'], ['review_date','Review date','date'],
  ['visibility','Instrument visibility',['','Visible','Partly visible','Not visible','Unable to assess']],
  ['reviewer_findings','Observations','textarea'],
  ['review_status','Review status',['Pending human review','In progress','Reviewed']]
];
for (const row of rows) {
  const form = document.createElement('fieldset');
  const legend = document.createElement('legend');
  legend.textContent = 'Reader assessment · frame ' + row.frame;
  form.append(legend);
  for (const [key, title, type] of fields) {
    const label = document.createElement('label');
    label.textContent = title;
    const input = document.createElement(Array.isArray(type) ? 'select' : type === 'textarea' ? 'textarea' : 'input');
    if (Array.isArray(type)) {
      for (const option of type) input.add(new Option(option || 'Choose visibility',option));
    } else if (input.tagName === 'INPUT') input.type = type;
    input.id = key + '-' + row.frame;
    input.value = row[key];
    input.addEventListener('input', () => {
      if (key === 'review_status' && input.value === 'Reviewed' &&
          !(row.reviewer.trim() && row.review_date && row.visibility)) {
        input.value = row.review_status;
        statusLine.textContent = 'Enter the reviewer, date and visibility before marking this frame reviewed.';
        return;
      }
      row[key] = input.value;
      if (row.review_status === 'Reviewed' && !(row.reviewer.trim() && row.review_date && row.visibility)) {
        row.review_status = 'In progress';
        document.getElementById('review_status-' + row.frame).value = row.review_status;
      }
      saveDraft();
    });
    label.append(input);
    form.append(label);
  }
  document.querySelector('#f' + row.frame).append(form);
}
updateCount();
function csvValue(value) {
  let text = String(value ?? '');
  if (/^[\s]*[=+@-]/.test(text)) text = "'" + text;
  return '"' + text.replaceAll('"', '""') + '"';
}
document.querySelector('#export').addEventListener('click', () => {
  const columns = Object.keys(rows[0]);
  const records = [columns, ...rows.map(row => columns.map(key => row[key]))];
  const csv = records.map(record => record.map(csvValue).join(',')).join('\r\n');
  const url = URL.createObjectURL(new Blob(['\uFEFF' + csv], {type: 'text/csv;charset=utf-8'}));
  const link = document.createElement('a');
  link.href = url; link.download = 'fluoroscopy-frame-review.csv'; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
});
