const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch(); const p = await b.newPage();
  await p.goto('file:///tmp/bookbuild/guide.html');
  await p.pdf({ path: process.argv[2], format: 'Letter', printBackground: true, displayHeaderFooter: true,
    headerTemplate: '<span></span>',
    footerTemplate: '<div style="font-size:8pt;width:100%;text-align:center;color:#888">HackRF Studio 2 guide · <span class="pageNumber"></span></div>',
    preferCSSPageSize: true });
  await b.close();
})();
