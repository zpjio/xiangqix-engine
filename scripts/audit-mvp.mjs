/**
 * Strict WebAssembly 1.0 MVP + zero-i64-boundary bytecode auditor.
 * Used for the `weapp-mvp-i32` variant targeting WeChat WXWebAssembly.
 */

function readUleb(buf, pos) {
  let result = 0;
  let shift = 0;
  while (true) {
    const byte = buf[pos++];
    result |= (byte & 0x7f) << shift;
    if ((byte & 0x80) === 0) return [result >>> 0, pos];
    shift += 7;
  }
}

function readSleb(buf, pos) {
  let result = 0;
  let shift = 0;
  while (true) {
    const byte = buf[pos++];
    result |= (byte & 0x7f) << shift;
    shift += 7;
    if ((byte & 0x80) === 0) {
      if (shift < 32 && (byte & 0x40) !== 0) {
        result |= -(1 << shift);
      }
      return [result, pos];
    }
  }
}

export function auditWeappMvp(wasmBytes) {
  const buf = wasmBytes instanceof Uint8Array ? wasmBytes : new Uint8Array(wasmBytes);
  if (buf.length < 8 || buf[0] !== 0x00 || buf[1] !== 0x61 || buf[2] !== 0x73 || buf[3] !== 0x6d) {
    throw new Error('invalid wasm magic');
  }

  const sections = new Map();
  let pos = 8;
  while (pos < buf.length) {
    const id = buf[pos++];
    const [len, next] = readUleb(buf, pos);
    if (id !== 0) sections.set(id, buf.subarray(next, next + len));
    pos = next + len;
  }

  // Section 1: Types
  const types = [];
  const multiValueTypes = [];
  if (sections.has(1)) {
    const s = sections.get(1);
    let p = 0;
    let cnt;
    [cnt, p] = readUleb(s, p);
    for (let i = 0; i < cnt; i++) {
      const form = s[p++];
      if (form !== 0x60) throw new Error(`unexpected type form 0x${form.toString(16)}`);
      let nParams;
      [nParams, p] = readUleb(s, p);
      const params = Array.from(s.subarray(p, p + nParams));
      p += nParams;
      let nResults;
      [nResults, p] = readUleb(s, p);
      const results = Array.from(s.subarray(p, p + nResults));
      p += nResults;
      types.push({ params, results });
      if (results.length > 1) multiValueTypes.push(i);
    }
  }

  // Section 2: Imports
  const importFuncTypes = [];
  const i64BoundaryViolations = [];
  if (sections.has(2)) {
    const s = sections.get(2);
    let p = 0;
    let cnt;
    [cnt, p] = readUleb(s, p);
    for (let i = 0; i < cnt; i++) {
      let ml;
      [ml, p] = readUleb(s, p);
      const mod = Buffer.from(s.subarray(p, p + ml)).toString('utf8');
      p += ml;
      let nl;
      [nl, p] = readUleb(s, p);
      const name = Buffer.from(s.subarray(p, p + nl)).toString('utf8');
      p += nl;
      const kind = s[p++];
      let idx;
      [idx, p] = readUleb(s, p);
      if (kind === 0) {
        importFuncTypes.push(idx);
        const t = types[idx];
        if (t && (t.params.includes(0x7e) || t.results.includes(0x7e))) {
          i64BoundaryViolations.push(`import ${mod}.${name}`);
        }
      }
    }
  }

  // Section 3: Functions
  const definedFuncTypes = [];
  if (sections.has(3)) {
    const s = sections.get(3);
    let p = 0;
    let cnt;
    [cnt, p] = readUleb(s, p);
    for (let i = 0; i < cnt; i++) {
      let typeIdx;
      [typeIdx, p] = readUleb(s, p);
      definedFuncTypes.push(typeIdx);
    }
  }

  // Section 7: Exports
  if (sections.has(7)) {
    const s = sections.get(7);
    let p = 0;
    let cnt;
    [cnt, p] = readUleb(s, p);
    for (let i = 0; i < cnt; i++) {
      let nl;
      [nl, p] = readUleb(s, p);
      const name = Buffer.from(s.subarray(p, p + nl)).toString('utf8');
      p += nl;
      const kind = s[p++];
      let idx;
      [idx, p] = readUleb(s, p);
      if (kind === 0) {
        const typeIdx =
          idx < importFuncTypes.length
            ? importFuncTypes[idx]
            : definedFuncTypes[idx - importFuncTypes.length];
        const t = types[typeIdx];
        if (t && (t.params.includes(0x7e) || t.results.includes(0x7e))) {
          i64BoundaryViolations.push(`export ${name}`);
        }
      }
    }
  }

  // Section 10: Code
  let fcCount = 0;
  let signExtCount = 0;
  let simdCount = 0;
  const fcSubOpcodes = {};
  if (sections.has(10)) {
    const s = sections.get(10);
    let p = 0;
    let cnt;
    [cnt, p] = readUleb(s, p);
    for (let i = 0; i < cnt; i++) {
      let bodyLen;
      [bodyLen, p] = readUleb(s, p);
      const body = s.subarray(p, p + bodyLen);
      p += bodyLen;

      let bp = 0;
      let nDecls;
      [nDecls, bp] = readUleb(body, bp);
      for (let d = 0; d < nDecls; d++) {
        [, bp] = readUleb(body, bp);
        bp += 1; // valtype
      }

      while (bp < body.length) {
        const op = body[bp++];
        if (op === 0x02 || op === 0x03 || op === 0x04) {
          const bt = body[bp];
          if (bt === 0x40 || (bt >= 0x6f && bt <= 0x7f)) {
            bp += 1;
          } else {
            [, bp] = readSleb(body, bp);
          }
        } else if (
          op === 0x0c ||
          op === 0x0d ||
          op === 0x10 ||
          (op >= 0x20 && op <= 0x26)
        ) {
          [, bp] = readUleb(body, bp);
        } else if (op === 0x0e) {
          let nTargets;
          [nTargets, bp] = readUleb(body, bp);
          for (let t = 0; t <= nTargets; t++) {
            [, bp] = readUleb(body, bp);
          }
        } else if (op === 0x11) {
          [, bp] = readUleb(body, bp);
          [, bp] = readUleb(body, bp);
        } else if (op === 0x1c) {
          let nTypes;
          [nTypes, bp] = readUleb(body, bp);
          bp += nTypes;
        } else if (op >= 0x28 && op <= 0x3e) {
          [, bp] = readUleb(body, bp);
          [, bp] = readUleb(body, bp);
        } else if (op === 0x3f || op === 0x40) {
          bp += 1;
        } else if (op === 0x41 || op === 0x42) {
          [, bp] = readSleb(body, bp);
        } else if (op === 0x43) {
          bp += 4;
        } else if (op === 0x44) {
          bp += 8;
        } else if (op >= 0xc0 && op <= 0xc4) {
          signExtCount += 1;
        } else if (op === 0xd0) {
          bp += 1;
        } else if (op === 0xd2) {
          [, bp] = readUleb(body, bp);
        } else if (op === 0xfc) {
          let sub;
          [sub, bp] = readUleb(body, bp);
          fcCount += 1;
          fcSubOpcodes[sub] = (fcSubOpcodes[sub] || 0) + 1;
          if (sub === 8) {
            [, bp] = readUleb(body, bp);
            bp += 1;
          } else if (sub === 9 || (sub >= 13 && sub <= 17)) {
            [, bp] = readUleb(body, bp);
          } else if (sub === 10) {
            bp += 2;
          } else if (sub === 11) {
            bp += 1;
          } else if (sub === 12 || sub === 14) {
            [, bp] = readUleb(body, bp);
            [, bp] = readUleb(body, bp);
          }
        } else if (op === 0xfd) {
          simdCount += 1;
          break;
        }
      }
    }
  }

  return {
    ok:
      fcCount === 0 &&
      signExtCount === 0 &&
      simdCount === 0 &&
      multiValueTypes.length === 0 &&
      i64BoundaryViolations.length === 0,
    fcCount,
    fcSubOpcodes,
    signExtCount,
    simdCount,
    multiValueTypes,
    i64BoundaryViolations,
  };
}
