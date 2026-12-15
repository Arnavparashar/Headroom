// Python-compatible number and string formatting, so engine messages are identical to the
// Python engine's (engine/*.py is the reference; tests/vectors.json checks every message).
//
// It also holds the exact-integer arithmetic the engine needs. Python integers have no size
// limit; a JavaScript number is exact only up to 2^53. The one product that goes beyond it is
// the size of a GGUF file times the active parameter count (about 1e23), so it is done in
// BigInt and divided with the same correct rounding Python uses for int / int.

export const MAX_SAFE = Number.MAX_SAFE_INTEGER;

/** Python's `format(x, ",")` for an integer: 1234567 -> "1,234,567". */
export function thousands(n) {
  if (typeof n === "bigint") n = n.toString();
  const text = String(n);
  const sign = text.startsWith("-") ? "-" : "";
  const digits = sign ? text.slice(1) : text;
  return sign + digits.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}

/** Python's `format(x, "g")`: six significant digits, no trailing zeros. */
export function formatG(x, precision = 6) {
  if (x === 0) return "0";
  if (!Number.isFinite(x)) return Number.isNaN(x) ? "nan" : (x < 0 ? "-inf" : "inf");
  const [mantissa, exponent] = roundedExponential(x, precision);   // "d.ddddd", e
  if (exponent < -4 || exponent >= precision) {
    const digits = stripZeros(mantissa);
    const sign = exponent < 0 ? "-" : "+";
    return `${digits}e${sign}${String(Math.abs(exponent)).padStart(2, "0")}`;
  }
  const decimals = precision - 1 - exponent;
  return stripZeros(fixedHalfEven(x, decimals));
}

// toExponential rounds a tie upward; Python rounds it to even. A tie needs the exact value to
// end in 5 and nothing after, which only a dyadic number can do, so it is checked on a long
// expansion and settled by hand.
function roundedExponential(x, precision) {
  const [mantissa, exponent] = x.toExponential(precision - 1).split("e");
  const [longMantissa, longExponent] = Math.abs(x).toExponential(precision + 19).split("e");
  const digits = longMantissa.replace(".", "");
  if (/^50*$/.test(digits.slice(precision))) {
    const kept = digits.slice(0, precision);
    if (Number(kept[kept.length - 1]) % 2 === 0) {
      // an exact tie after an even digit: Python keeps it, JavaScript went up
      return [(x < 0 ? "-" : "") + kept[0] + "." + kept.slice(1), Number(longExponent)];
    }
  }
  return [mantissa, Number(exponent)];
}

function stripZeros(text) {
  if (!text.includes(".")) return text;
  return text.replace(/0+$/, "").replace(/\.$/, "");
}

/** Python's `format(x, ".Nf")`, rounding an exact tie to even. */
export function fixedHalfEven(x, decimals) {
  const text = x.toFixed(decimals);
  const scaled = Math.abs(x) * 10 ** decimals;
  if (Number.isFinite(scaled) && scaled < MAX_SAFE && scaled % 1 === 0.5 && scaled / 10 ** decimals === Math.abs(x)) {
    const down = Math.floor(scaled);
    const even = down % 2 === 0 ? down : down + 1;
    return (x < 0 ? "-" : "") + (even / 10 ** decimals).toFixed(decimals);
  }
  return text;
}

/** Python's repr() of a string, for messages that use `{value!r}`. */
export function pyRepr(text) {
  const quote = text.includes("'") && !text.includes('"') ? '"' : "'";
  const escaped = text.replace(/\\/g, "\\\\").replace(new RegExp(quote, "g"), "\\" + quote)
    .replace(/\n/g, "\\n").replace(/\r/g, "\\r").replace(/\t/g, "\\t");
  return quote + escaped + quote;
}

/** a * b * c ... of integers as Python computes it (exactly), returned as the nearest number. */
export function intProduct(...factors) {
  let product = 1;
  for (const f of factors) product *= f;
  if (Math.abs(product) <= MAX_SAFE) return product;
  return Number(factors.reduce((acc, f) => acc * BigInt(f), 1n));
}

/** Python's int / int: the correctly rounded quotient of two integers of any size. */
export function intDivide(a, b) {
  const x = typeof a === "bigint" ? a : BigInt(a);
  const y = typeof b === "bigint" ? b : BigInt(b);
  if (y === 0n) throw new RangeError("division by zero");
  const negative = (x < 0n) !== (y < 0n);
  let p = x < 0n ? -x : x;
  const q = y < 0n ? -y : y;
  if (p === 0n) return 0;
  // Scale so the quotient has at least 66 bits, then fold the remainder into a sticky bit:
  // Number(BigInt) rounds to nearest even, and the sticky bit makes a true tie impossible.
  const bits = (n) => n.toString(2).length;
  const shift = Math.max(0, 66 - (bits(p) - bits(q)));
  p <<= BigInt(shift);
  let quotient = p / q;
  if (p % q !== 0n) quotient = quotient * 2n + 1n;
  else quotient *= 2n;
  const value = Number(quotient) / 2 ** (shift + 1);
  return negative ? -value : value;
}
