// How DeepSeek Works contents (deepseek/index.html): client-side filter over the list
// the book generator writes. Without this script the full list still shows; with it,
// typing filters chapters by number, title or part (and appendices by letter or title).
// Deferred, so the page is parsed when it runs.
(function () {
    var input = document.getElementById('tocSearch');
    var empty = document.getElementById('tocEmpty');
    var groups = document.querySelectorAll('.toc-group');
    if (!input || !empty) { return; }

    // A query typed with straight quotes still matches curly ones, and the other way round.
    function fold(s) {
        return String(s).toLowerCase().replace(/[‘’]/g, "'").replace(/[“”]/g, '"');
    }

    var rows = [];
    for (var g = 0; g < groups.length; g++) {
        // Match the part's name (not its gloss, which names every topic in the group).
        var name = groups[g].querySelector('.toc-group-name');
        var part = fold(name ? name.textContent : '');
        var items = groups[g].querySelectorAll('.toc-rows > li');
        for (var i = 0; i < items.length; i++) {
            var num = items[i].querySelector('.toc-num');
            var title = items[i].querySelector('.toc-title');
            rows.push({
                li: items[i],
                group: groups[g],
                text: fold((num ? num.textContent : '') + ' ' + (title ? title.textContent : '')) + ' ' + part
            });
        }
    }

    function filter() {
        var q = fold(input.value).trim();
        var shown = 0;
        for (var g = 0; g < groups.length; g++) { groups[g].hidden = true; }
        for (var r = 0; r < rows.length; r++) {
            var hit = !q || rows[r].text.indexOf(q) !== -1;
            rows[r].li.hidden = !hit;
            if (hit) {
                rows[r].group.hidden = false;
                shown++;
            }
        }
        empty.hidden = shown !== 0;
    }

    input.addEventListener('input', filter);
    if (input.value) { filter(); }  // a query the browser restored on back/forward
})();
