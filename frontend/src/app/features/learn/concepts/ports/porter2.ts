/**
 * The English (Porter2) Snowball stemmer, a line-by-line TypeScript copy of the Python that
 * Explainify's tokenize() calls: snowballstemmer 3.2.1, english_stemmer.py ("Generated from
 * english.sbl by Snowball 3.2.1") and its basestemmer.py runtime.
 *
 * It is a copy, so it is checked: ports.spec.ts stems every word in recorded/goldens/stems.json
 * (words recorded from the real Python by backend/learning_tools/record_examples.py) and expects
 * exactly the Python's stem for each.
 *
 * The Python's try/raise labels are written here as labelled blocks: `raise labN()` is
 * `break labN`, and a Python `break` out of `while True` is a plain `break`.
 */

class Among {
  constructor(
    readonly s: string,
    readonly substringI: number,
    readonly result: number,
  ) {}
}
const am = (s: string, i: number, r: number) => new Among(s, i, r);

const G_AEO = 'aeo';
const G_V = 'aeiouy';
const G_V_WXY = 'Yaeiouwxy';
const G_VALID_LI = 'cdeghkmnrt';

const A_0 = ['arsen', 'commun', 'emerg', 'gener', 'inter', 'later', 'organ', 'past', 'univers'].map((s) => am(s, -1, -1));
const A_1 = [am("'", -1, 1), am("'s'", 0, 1), am("'s", -1, 1)];
const A_2 = [am('ied', -1, 2), am('s', -1, 3), am('ies', 1, 2), am('sses', 1, 1), am('ss', 1, -1), am('us', 1, -1)];
const A_3 = [am('succ', -1, 1), am('proc', -1, 1), am('exc', -1, 1)];
const A_4 = [
  am('even', -1, 2), am('cann', -1, 2), am('inn', -1, 2), am('earr', -1, 2), am('herr', -1, 2), am('out', -1, 2),
  am('y', -1, 1),
];
const A_5 = [am('', -1, -1), am('ed', 0, 2), am('eed', 1, 1), am('ing', 0, 3), am('edly', 0, 2), am('eedly', 4, 1), am('ingly', 0, 2)];
const A_6 = [
  am('', -1, 3), am('bb', 0, 2), am('dd', 0, 2), am('ff', 0, 2), am('gg', 0, 2), am('bl', 0, 1), am('mm', 0, 2),
  am('nn', 0, 2), am('pp', 0, 2), am('rr', 0, 2), am('at', 0, 1), am('tt', 0, 2), am('iz', 0, 1),
];
const A_7 = [
  am('anci', -1, 3), am('enci', -1, 2), am('ogi', -1, 14), am('li', -1, 16), am('bli', 3, 12), am('abli', 4, 4),
  am('alli', 3, 8), am('fulli', 3, 9), am('lessli', 3, 15), am('ousli', 3, 10), am('entli', 3, 5), am('aliti', -1, 8),
  am('biliti', -1, 12), am('iviti', -1, 11), am('tional', -1, 1), am('ational', 14, 7), am('alism', -1, 8),
  am('ation', -1, 7), am('ization', 17, 6), am('izer', -1, 6), am('ator', -1, 7), am('iveness', -1, 11),
  am('fulness', -1, 9), am('ousness', -1, 10), am('ogist', -1, 13),
];
const STEP2: Record<number, string> = {
  1: 'tion', 2: 'ence', 3: 'ance', 4: 'able', 5: 'ent', 6: 'ize', 7: 'ate', 8: 'al', 9: 'ful', 10: 'ous', 11: 'ive',
  12: 'ble', 13: 'og', 15: 'less',
};
const A_8 = [
  am('icate', -1, 4), am('ative', -1, 6), am('alize', -1, 3), am('iciti', -1, 4), am('ical', -1, 4),
  am('tional', -1, 1), am('ational', 5, 2), am('ful', -1, 5), am('ness', -1, 5),
];
const STEP3: Record<number, string> = { 1: 'tion', 2: 'ate', 3: 'al', 4: 'ic', 5: '' };
const A_9 = [
  am('ic', -1, 1), am('ance', -1, 1), am('ence', -1, 1), am('able', -1, 1), am('ible', -1, 1), am('ate', -1, 1),
  am('ive', -1, 1), am('ize', -1, 1), am('iti', -1, 1), am('al', -1, 1), am('ism', -1, 1), am('ion', -1, 2),
  am('er', -1, 1), am('ous', -1, 1), am('ant', -1, 1), am('ent', -1, 1), am('ment', 15, 1), am('ement', 16, 1),
];
const A_10 = [am('e', -1, 1), am('l', -1, 2)];
const A_11 = [
  am('andes', -1, -1), am('atlas', -1, -1), am('bias', -1, -1), am('cosmos', -1, -1), am('early', -1, 6),
  am('gently', -1, 4), am('howe', -1, -1), am('idly', -1, 3), am('news', -1, -1), am('only', -1, 7),
  am('singly', -1, 8), am('skies', -1, 2), am('skis', -1, 1), am('sky', -1, -1), am('ugly', -1, 5),
];
const AS_11 = ['ski', 'sky', 'idl', 'gentl', 'ugli', 'earli', 'onli', 'singl'];

class EnglishStemmer {
  private current = '';
  private cursor = 0;
  private limit = 0;
  private limitBackward = 0;
  private bra = 0;
  private ket = 0;

  stemWord(word: string): string {
    this.current = word;
    this.cursor = 0;
    this.limit = word.length;
    this.limitBackward = 0;
    this.bra = this.ket = 0;
    this.stem();
    return this.current;
  }

  // --- basestemmer.py -----------------------------------------------------------------------------

  private at(i: number): string {
    return this.current[i];
  }

  private inGrouping(s: string): boolean {
    if (this.cursor >= this.limit) return false;
    if (!s.includes(this.at(this.cursor))) return false;
    this.cursor += 1;
    return true;
  }

  private goInGrouping(s: string): boolean {
    while (this.cursor < this.limit) {
      if (!s.includes(this.at(this.cursor))) return true;
      this.cursor += 1;
    }
    return false;
  }

  private inGroupingB(s: string): boolean {
    if (this.cursor <= this.limitBackward) return false;
    if (!s.includes(this.at(this.cursor - 1))) return false;
    this.cursor -= 1;
    return true;
  }

  private goOutGrouping(s: string): boolean {
    while (this.cursor < this.limit) {
      if (s.includes(this.at(this.cursor))) return true;
      this.cursor += 1;
    }
    return false;
  }

  private outGroupingB(s: string): boolean {
    if (this.cursor <= this.limitBackward) return false;
    if (!s.includes(this.at(this.cursor - 1))) {
      this.cursor -= 1;
      return true;
    }
    return false;
  }

  private goOutGroupingB(s: string): boolean {
    while (this.cursor > this.limitBackward) {
      if (s.includes(this.at(this.cursor - 1))) return true;
      this.cursor -= 1;
    }
    return false;
  }

  private eqSB(s: string): boolean {
    if (this.current.slice(this.limitBackward, this.cursor).endsWith(s)) {
      this.cursor -= s.length;
      return true;
    }
    return false;
  }

  private findAmong(v: Among[]): number {
    let i = 0;
    let j = v.length;
    const c = this.cursor;
    const l = this.limit;
    let commonI = 0;
    let commonJ = 0;
    let firstKeyInspected = false;
    while (true) {
      const k = i + ((j - i) >> 1);
      let diff = 0;
      let common = Math.min(commonI, commonJ);
      const w = v[k];
      for (let i2 = common; i2 < w.s.length; i2++) {
        if (c + common === l) {
          diff = -1;
          break;
        }
        diff = this.current.charCodeAt(c + common) - w.s.charCodeAt(i2);
        if (diff !== 0) break;
        common += 1;
      }
      if (diff < 0) {
        j = k;
        commonJ = common;
      } else {
        i = k;
        commonI = common;
      }
      if (j - i <= 1) {
        if (i > 0) break;
        if (j === i) break;
        if (firstKeyInspected) break;
        firstKeyInspected = true;
      }
    }
    while (true) {
      const w = v[i];
      if (commonI >= w.s.length) {
        this.cursor = c + w.s.length;
        return w.result;
      }
      i = w.substringI;
      if (i < 0) return 0;
    }
  }

  private findAmongB(v: Among[]): number {
    let i = 0;
    let j = v.length;
    const c = this.cursor;
    const lb = this.limitBackward;
    let commonI = 0;
    let commonJ = 0;
    let firstKeyInspected = false;
    while (true) {
      const k = i + ((j - i) >> 1);
      let diff = 0;
      let common = Math.min(commonI, commonJ);
      const w = v[k];
      for (let i2 = w.s.length - 1 - common; i2 >= 0; i2--) {
        if (c - common === lb) {
          diff = -1;
          break;
        }
        diff = this.current.charCodeAt(c - 1 - common) - w.s.charCodeAt(i2);
        if (diff !== 0) break;
        common += 1;
      }
      if (diff < 0) {
        j = k;
        commonJ = common;
      } else {
        i = k;
        commonI = common;
      }
      if (j - i <= 1) {
        if (i > 0) break;
        if (j === i) break;
        if (firstKeyInspected) break;
        firstKeyInspected = true;
      }
    }
    while (true) {
      const w = v[i];
      if (commonI >= w.s.length) {
        this.cursor = c - w.s.length;
        return w.result;
      }
      i = w.substringI;
      if (i < 0) return 0;
    }
  }

  private replaceS(cBra: number, cKet: number, s: string): number {
    const adjustment = s.length - (cKet - cBra);
    this.current = this.current.slice(0, cBra) + s + this.current.slice(cKet);
    this.limit += adjustment;
    if (this.cursor >= cKet) this.cursor += adjustment;
    else if (this.cursor > cBra) this.cursor = cBra;
    return adjustment;
  }

  private sliceFrom(s: string): void {
    this.replaceS(this.bra, this.ket, s);
    this.ket = this.bra + s.length;
  }

  private sliceDel(): void {
    this.sliceFrom('');
  }

  // --- english_stemmer.py -------------------------------------------------------------------------

  private shortv(): boolean {
    while (true) {
      const v1 = this.limit - this.cursor;
      lab0: {
        if (!this.outGroupingB(G_V_WXY)) break lab0;
        if (!this.inGroupingB(G_V)) break lab0;
        if (!this.outGroupingB(G_V)) break lab0;
        break;
      }
      this.cursor = this.limit - v1;
      lab0b: {
        if (!this.outGroupingB(G_V)) break lab0b;
        if (!this.inGroupingB(G_V)) break lab0b;
        if (this.cursor > this.limitBackward) break lab0b;
        break;
      }
      this.cursor = this.limit - v1;
      if (!this.eqSB('past')) return false;
      break;
    }
    return true;
  }

  private stem(): void {
    let amongVar: number;
    outer: while (true) {
      const v1 = this.cursor;
      // Exceptions: whole words with a fixed stem.
      lab0a: {
        this.bra = this.cursor;
        amongVar = this.findAmong(A_11);
        if (amongVar === 0) break lab0a;
        this.ket = this.cursor;
        if (this.cursor < this.limit) break lab0a;
        if (amongVar > 0) this.sliceFrom(AS_11[amongVar - 1]);
        break outer;
      }
      this.cursor = v1;
      // Words of fewer than three letters are left as they are.
      lab0b: {
        lab1: {
          if (this.cursor + 3 > this.limit) break lab1;
          this.cursor += 3;
          break lab0b;
        }
        break outer;
      }
      this.cursor = v1;
      // Initial apostrophe removed; y at the start or after a vowel marked as consonant Y.
      let bYFound = false;
      {
        const v2 = this.cursor;
        lab1: {
          this.bra = this.cursor;
          if (this.cursor === this.limit || this.at(this.cursor) !== "'") break lab1;
          this.cursor += 1;
          this.ket = this.cursor;
          this.sliceDel();
        }
        this.cursor = v2;
        const v3 = this.cursor;
        lab1b: {
          this.bra = this.cursor;
          if (this.cursor === this.limit || this.at(this.cursor) !== 'y') break lab1b;
          this.cursor += 1;
          this.ket = this.cursor;
          this.sliceFrom('Y');
          bYFound = true;
        }
        this.cursor = v3;
        const v4 = this.cursor;
        while (true) {
          const v5 = this.cursor;
          lab2: {
            while (true) {
              const v6 = this.cursor;
              lab3: {
                if (!this.inGrouping(G_V)) break lab3;
                this.bra = this.cursor;
                if (this.cursor === this.limit || this.at(this.cursor) !== 'y') break lab3;
                this.cursor += 1;
                this.ket = this.cursor;
                this.cursor = v6;
                break;
              }
              this.cursor = v6;
              if (this.cursor >= this.limit) break lab2;
              this.cursor += 1;
            }
            this.sliceFrom('Y');
            bYFound = true;
            continue;
          }
          this.cursor = v5;
          break;
        }
        this.cursor = v4;
      }
      // R1 and R2.
      let ip1 = this.limit;
      let ip2 = this.limit;
      {
        const v7 = this.cursor;
        lab1: {
          while (true) {
            const v8 = this.cursor;
            lab2: {
              if (this.findAmong(A_0) === 0) break lab2;
              break;
            }
            this.cursor = v8;
            if (!this.goOutGrouping(G_V)) break lab1;
            this.cursor += 1;
            if (!this.goInGrouping(G_V)) break lab1;
            this.cursor += 1;
            break;
          }
          ip1 = this.cursor;
          if (!this.goOutGrouping(G_V)) break lab1;
          this.cursor += 1;
          if (!this.goInGrouping(G_V)) break lab1;
          this.cursor += 1;
          ip2 = this.cursor;
        }
        this.cursor = v7;
      }
      this.limitBackward = this.cursor;
      this.cursor = this.limit;
      // Step 1a.
      const v9 = this.limit - this.cursor;
      lab0c: {
        const v10 = this.limit - this.cursor;
        lab1: {
          this.ket = this.cursor;
          if (this.findAmongB(A_1) === 0) {
            this.cursor = this.limit - v10;
            break lab1;
          }
          this.bra = this.cursor;
          this.sliceDel();
        }
        this.ket = this.cursor;
        amongVar = this.findAmongB(A_2);
        if (amongVar === 0) break lab0c;
        this.bra = this.cursor;
        if (amongVar === 1) {
          this.sliceFrom('ss');
        } else if (amongVar === 2) {
          while (true) {
            const v11 = this.limit - this.cursor;
            lab1b: {
              if (this.cursor - 2 < this.limitBackward) break lab1b;
              this.cursor -= 2;
              this.sliceFrom('i');
              break;
            }
            this.cursor = this.limit - v11;
            this.sliceFrom('ie');
            break;
          }
        } else if (amongVar === 3) {
          if (this.cursor <= this.limitBackward) break lab0c;
          this.cursor -= 1;
          if (!this.goOutGroupingB(G_V)) break lab0c;
          this.cursor -= 1;
          this.sliceDel();
        }
      }
      this.cursor = this.limit - v9;
      // Step 1b.
      const v12 = this.limit - this.cursor;
      lab0d: {
        this.ket = this.cursor;
        amongVar = this.findAmongB(A_5);
        this.bra = this.cursor;
        while (true) {
          const v13 = this.limit - this.cursor;
          lab1: {
            if (amongVar === 1) {
              const v14 = this.limit - this.cursor;
              lab2: {
                if (ip1 > this.cursor) break lab2;
                while (true) {
                  const v15 = this.limit - this.cursor;
                  lab3: {
                    if (this.findAmongB(A_3) === 0) break lab3;
                    if (this.cursor > this.limitBackward) break lab3;
                    break;
                  }
                  this.cursor = this.limit - v15;
                  this.sliceFrom('ee');
                  break;
                }
              }
              this.cursor = this.limit - v14;
            } else if (amongVar === 2) {
              break lab1;
            } else if (amongVar === 3) {
              amongVar = this.findAmongB(A_4);
              if (amongVar === 0) break lab1;
              if (amongVar === 1) {
                const v16 = this.limit - this.cursor;
                if (!this.outGroupingB(G_V)) break lab1;
                if (this.cursor > this.limitBackward) break lab1;
                this.cursor = this.limit - v16;
                this.bra = this.cursor;
                this.sliceFrom('ie');
              } else if (this.cursor > this.limitBackward) {
                break lab1;
              }
            }
            break;
          }
          this.cursor = this.limit - v13;
          const v17 = this.limit - this.cursor;
          if (!this.goOutGroupingB(G_V)) break lab0d;
          this.cursor -= 1;
          this.cursor = this.limit - v17;
          this.sliceDel();
          this.ket = this.cursor;
          this.bra = this.cursor;
          const v18 = this.limit - this.cursor;
          amongVar = this.findAmongB(A_6);
          if (amongVar === 1) {
            this.sliceFrom('e');
            break lab0d;
          } else if (amongVar === 2) {
            const v19 = this.limit - this.cursor;
            lab1b: {
              if (!this.inGroupingB(G_AEO)) break lab1b;
              if (this.cursor > this.limitBackward) break lab1b;
              break lab0d;
            }
            this.cursor = this.limit - v19;
          } else {
            if (this.cursor !== ip1) break lab0d;
            const v20 = this.limit - this.cursor;
            if (!this.shortv()) break lab0d;
            this.cursor = this.limit - v20;
            this.sliceFrom('e');
            break lab0d;
          }
          this.cursor = this.limit - v18;
          this.ket = this.cursor;
          if (this.cursor <= this.limitBackward) break lab0d;
          this.cursor -= 1;
          this.bra = this.cursor;
          this.sliceDel();
          break;
        }
      }
      this.cursor = this.limit - v12;
      // Step 1c.
      const v21 = this.limit - this.cursor;
      lab0e: {
        this.ket = this.cursor;
        while (true) {
          lab1: {
            if (this.cursor <= this.limitBackward || this.at(this.cursor - 1) !== 'y') break lab1;
            this.cursor -= 1;
            break;
          }
          if (this.cursor <= this.limitBackward || this.at(this.cursor - 1) !== 'Y') break lab0e;
          this.cursor -= 1;
          break;
        }
        this.bra = this.cursor;
        if (!this.outGroupingB(G_V)) break lab0e;
        if (this.cursor <= this.limitBackward) break lab0e;
        this.sliceFrom('i');
      }
      this.cursor = this.limit - v21;
      // Step 2.
      const v22 = this.limit - this.cursor;
      lab0f: {
        this.ket = this.cursor;
        amongVar = this.findAmongB(A_7);
        if (amongVar === 0) break lab0f;
        this.bra = this.cursor;
        if (ip1 > this.cursor) break lab0f;
        if (amongVar === 14) {
          if (this.cursor <= this.limitBackward || this.at(this.cursor - 1) !== 'l') break lab0f;
          this.cursor -= 1;
          this.sliceFrom('og');
        } else if (amongVar in STEP2) {
          this.sliceFrom(STEP2[amongVar]);
        } else {
          if (!this.inGroupingB(G_VALID_LI)) break lab0f;
          this.sliceDel();
        }
      }
      this.cursor = this.limit - v22;
      // Step 3.
      const v23 = this.limit - this.cursor;
      lab0g: {
        this.ket = this.cursor;
        amongVar = this.findAmongB(A_8);
        if (amongVar === 0) break lab0g;
        this.bra = this.cursor;
        if (ip1 > this.cursor) break lab0g;
        if (amongVar in STEP3) {
          this.sliceFrom(STEP3[amongVar]);
        } else {
          if (ip2 > this.cursor) break lab0g;
          this.sliceDel();
        }
      }
      this.cursor = this.limit - v23;
      // Step 4.
      const v24 = this.limit - this.cursor;
      lab0h: {
        this.ket = this.cursor;
        amongVar = this.findAmongB(A_9);
        if (amongVar === 0) break lab0h;
        this.bra = this.cursor;
        if (ip2 > this.cursor) break lab0h;
        if (amongVar === 1) {
          this.sliceDel();
        } else {
          while (true) {
            lab1: {
              if (this.cursor <= this.limitBackward || this.at(this.cursor - 1) !== 's') break lab1;
              this.cursor -= 1;
              break;
            }
            if (this.cursor <= this.limitBackward || this.at(this.cursor - 1) !== 't') break lab0h;
            this.cursor -= 1;
            break;
          }
          this.sliceDel();
        }
      }
      this.cursor = this.limit - v24;
      // Step 5.
      const v25 = this.limit - this.cursor;
      lab0i: {
        this.ket = this.cursor;
        amongVar = this.findAmongB(A_10);
        if (amongVar === 0) break lab0i;
        this.bra = this.cursor;
        if (amongVar === 1) {
          while (true) {
            lab1: {
              if (ip2 > this.cursor) break lab1;
              break;
            }
            if (ip1 > this.cursor) break lab0i;
            const v26 = this.limit - this.cursor;
            lab1b: {
              if (!this.shortv()) break lab1b;
              break lab0i;
            }
            this.cursor = this.limit - v26;
            break;
          }
          this.sliceDel();
        } else {
          if (ip2 > this.cursor) break lab0i;
          if (this.cursor <= this.limitBackward || this.at(this.cursor - 1) !== 'l') break lab0i;
          this.cursor -= 1;
          this.sliceDel();
        }
      }
      this.cursor = this.limit - v25;
      this.cursor = this.limitBackward;
      // Marked Y back to y.
      const v27 = this.cursor;
      lab0j: {
        if (!bYFound) break lab0j;
        while (true) {
          const v28 = this.cursor;
          lab1: {
            while (true) {
              const v29 = this.cursor;
              lab2: {
                this.bra = this.cursor;
                if (this.cursor === this.limit || this.at(this.cursor) !== 'Y') break lab2;
                this.cursor += 1;
                this.ket = this.cursor;
                this.cursor = v29;
                break;
              }
              this.cursor = v29;
              if (this.cursor >= this.limit) break lab1;
              this.cursor += 1;
            }
            this.sliceFrom('y');
            continue;
          }
          this.cursor = v28;
          break;
        }
      }
      this.cursor = v27;
      break;
    }
  }
}

const stemmer = new EnglishStemmer();

export function stem(word: string): string {
  return stemmer.stemWord(word);
}
