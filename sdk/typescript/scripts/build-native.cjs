const { execFileSync } = require('node:child_process');
const { resolve } = require('node:path');
const ext = { darwin: 'dylib', win32: 'dll' }[process.platform] ?? 'so';
execFileSync('go', ['build', '-buildmode=c-shared', '-o', 'ext/libravdb.' + ext, '../cgo'], {
    cwd: resolve(__dirname, '..'), stdio: 'inherit',
});
