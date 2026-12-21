/*
 * finite_simple_groups.cpp
 *
 *  Created on: Dec 19, 2026
 *      Author: betten
 */




 /*
  * C++ translation of the supplied Scheme program to calculate the
  * orders of finite simple groups.
  *
  * http://www.madore.org/~david/math/simplegroups.html
  * 
  * This program is distributed under the terms of the GNU General
  * Public License: you are free to redistribute it and to modify it,
  * provided you make your modifications available under the terms of
  * the said license if you redistribute them. Because this program
  * is distributed freely, there is ABSOLUTELY NO WARRANTY, express or
  * implied.
  *
  * The original program did not specify a GPL version.
  *
  * Requires C++17 and the Orbiter C++ library (tested API: build 3403).
  * No GMP dependency.
  *
  * Build against an Orbiter checkout that has already been compiled for
  * your operating system and architecture:
  *
  *   ORBITER=/path/to/orbiter
  *   c++ -std=c++17 -O2 -I"$ORBITER/src/lib" finite_simple_groups_orbiter.cpp \
  *       "$ORBITER/src/lib/liborbiter.a" -pthread -lm -o simplegroups_orbiter
  *
  * Alternatively use the accompanying Makefile:
  *   make -f Makefile.simplegroups ORBITER=/path/to/orbiter CXX=clang++
  *
  * Define SIMPLE_GROUPS_NO_MAIN to embed the functions into another Orbiter
  * program, and use its existing orbiter_session (never create a second).
  *
  * Examples:
  *   ./simplegroups_orbiter 1000000
  *   ./simplegroups_orbiter --html 1000000 > groups.html
  *   ./simplegroups_orbiter --legacy 1000000
  *   ./simplegroups_orbiter --self-test
  */

 #include <algorithm>
 #include <cstdint>
 #include <memory>
 #include <type_traits>
 #include <utility>
 #include <functional>
 #include <initializer_list>
 #include <iostream>
 #include <limits>
 #include <stdexcept>
 #include <string>
 #include <vector>

 #include "layer1_foundations/foundations.h"
 // Orbiter build 3403 defines legacy true/false macros; restore keywords
 // in this C++ translation unit (not in the Orbiter library itself).
 #ifdef true
 #undef true
 #endif
 #ifdef false
 #undef false
 #endif

 namespace simple_groups {

 // Orbiter's longinteger_object is an owning type with explicit copy/swap
 // operations. Its implicit C++ copy would copy the digit-buffer pointer.
 // This small value-semantic adapter makes temporaries, vectors and sorting
 // safe, while performing every arithmetic operation in Orbiter.
 //
 // An orbiter_session must already be alive before any Integer is created,
 // and must outlive all Integer objects. The standalone main below does this;
 // when embedded inside Orbiter, reuse the application's existing session.
 using NativeInteger =
     orbiter::layer1_foundations::algebra::ring_theory::longinteger_object;
 using NativeDomain =
     orbiter::layer1_foundations::algebra::ring_theory::longinteger_domain;
 using Word = unsigned long; // rank, prime base, and exponent

 class Integer {
 private:
     // Orbiter's arithmetic API accepts non-const references, even for input
     // arguments. Some routines normalize them without changing their value.
     mutable NativeInteger value_;

     void set_decimal(const std::string& decimal) {
         const bool negative = !decimal.empty() && decimal.front() == '-';
         const std::string digits = negative ? decimal.substr(1) : decimal;
         if (digits.empty() ||
             digits.find_first_not_of("0123456789") != std::string::npos) {
             throw std::invalid_argument("Invalid decimal integer: " + decimal);
         }
         // The native parser expects unsigned decimal digits.
         value_.create_from_base_10_string(digits.c_str(), 0);
         if (negative) value_.negate();
     }

 public:
     Integer() { value_.zero(); }

     // Do not narrow arbitrary unsigned machine integers to signed long.
     template<class T, std::enable_if_t<std::is_integral_v<T>, int> = 0>
     Integer(T x) {
         if constexpr (std::is_signed_v<T>) {
             const auto v = static_cast<std::intmax_t>(x);
             // Orbiter create(long) negates negative inputs; avoid LONG_MIN.
             if (v > std::numeric_limits<long>::min() &&
                 v <= std::numeric_limits<long>::max()) {
                 value_.create(static_cast<long>(v));
             } else {
                 set_decimal(std::to_string(v));
             }
         } else {
             const auto v = static_cast<std::uintmax_t>(x);
             if (v <= static_cast<std::uintmax_t>(std::numeric_limits<long>::max())) {
                 value_.create(static_cast<long>(v));
             } else {
                 set_decimal(std::to_string(v));
             }
         }
     }

     explicit Integer(const std::string& decimal) { set_decimal(decimal); }
     explicit Integer(const char* decimal) { set_decimal(decimal); }

     // Import/export a native Orbiter integer by deep copy.
     explicit Integer(NativeInteger& source) { source.assign_to(value_); }
     void copy_to(NativeInteger& destination) const { value_.assign_to(destination); }

     Integer(const Integer& other) { other.value_.assign_to(value_); }
     Integer(Integer&& other) : Integer() { value_.swap_with(other.value_); }

     Integer& operator=(const Integer& other) {
         if (this != &other) other.value_.assign_to(value_);
         return *this;
     }
     Integer& operator=(Integer&& other) {
         if (this != &other) value_.swap_with(other.value_);
         return *this;
     }

     std::string str() const { return value_.stringify(); }

     friend std::ostream& operator<<(std::ostream& out, const Integer& x) {
         // Avoid Orbiter's optional scientific-notation annotation.
         return x.value_.print_not_scientific(out);
     }

     friend int compare(const Integer& a, const Integer& b) {
         NativeDomain D;
         return D.compare(a.value_, b.value_);
     }

     friend bool operator<(const Integer& a, const Integer& b) { return compare(a,b) < 0; }
     friend bool operator>(const Integer& a, const Integer& b) { return compare(a,b) > 0; }
     friend bool operator<=(const Integer& a, const Integer& b) { return compare(a,b) <= 0; }
     friend bool operator>=(const Integer& a, const Integer& b) { return compare(a,b) >= 0; }
     friend bool operator==(const Integer& a, const Integer& b) { return compare(a,b) == 0; }
     friend bool operator!=(const Integer& a, const Integer& b) { return compare(a,b) != 0; }

     friend Integer operator+(const Integer& a, const Integer& b) {
         NativeDomain D;
         Integer result;
         D.add(a.value_, b.value_, result.value_);
         return result;
     }

     Integer operator-() const {
         Integer result(*this);
         result.value_.negate();
         return result;
     }

     friend Integer operator-(const Integer& a, const Integer& b) {
         // D.add handles both positive and negative operands.
         return a + (-b);
     }

     friend Integer operator*(const Integer& a, const Integer& b) {
         NativeDomain D;
         Integer result;
         D.mult(a.value_, b.value_, result.value_);
         return result;
     }

     Integer& operator+=(const Integer& b) { return *this = *this + b; }
     Integer& operator-=(const Integer& b) { return *this = *this - b; }
     Integer& operator*=(const Integer& b) { return *this = *this * b; }

     friend Integer gcd(const Integer&, const Integer&);
     friend Integer power(const Integer&, Word);
     friend Integer fact(Word);
     friend Integer e_quotient(const Integer&, const Integer&);
 };

 using Continuation = std::function<void(const std::string&, const Integer&)>;

 struct Group {
     std::string tag;
     Integer order;
 };

 // Exact integer arithmetic implemented via Orbiter's native domain.
 Integer gcd(const Integer& a, const Integer& b) {
     NativeDomain D;
     Integer aa(a), bb(b), result, u, v;
     // extended_gcd may temporarily modify its inputs' signs.
     D.extended_gcd(aa.value_, bb.value_, result.value_, u.value_, v.value_, 0);
     return result;
 }

 int checked_int(Word n, const char* what) {
     if (n > static_cast<Word>(std::numeric_limits<int>::max())) {
         throw std::overflow_error(std::string(what) + " exceeds Orbiter's int API");
     }
     return static_cast<int>(n);
 }

 Integer power(const Integer& base, Word exponent) {
     NativeDomain D;
     Integer result(base);
     D.power_int(result.value_, checked_int(exponent, "Exponent"));
     return result;
 }

 Integer fact(Word n) {
     NativeDomain D;
     Integer result;
     D.factorial(result.value_, checked_int(n, "Factorial argument"));
     return result;
 }

 Integer e_quotient(const Integer& a, const Integer& b) {
     if (b == 0) throw std::domain_error("Division by zero");
     NativeDomain D;
     Integer aa(a), bb(b), result, remainder;
     // Orbiter integral_division accepts nonnegative arguments.
     const bool negative = (aa.value_.sign() != bb.value_.sign());
     if (aa.value_.sign()) aa.value_.negate();
     if (bb.value_.sign()) bb.value_.negate();
     D.integral_division(aa.value_, bb.value_, result.value_, remainder.value_, 0);
     if (!remainder.value_.is_zero()) {
         throw std::domain_error("Non-exact integer quotient");
     }
     if (negative) result.value_.negate();
     return result;
 }

 // Exact trial-division primality test; no floating-point square root.
 bool is_prime(Word p) {
     if (p < 2) return false;
     if (p % 2 == 0) return p == 2;
     for (Word d = 3; d <= p / d; d += 2) {
         if (p % d == 0) return false;
     }
     return true;
 }

 Word next_word(Word x) {
     if (x == std::numeric_limits<Word>::max()) {
         throw std::overflow_error("Native rank, prime base, or exponent exhausted");
     }
     return x + 1;
 }

 // Products of factors occurring in the order formulae.
 // In the twisted case, replace q^i - 1 with q^i - (-1)^i.
 Integer factor(const Integer& q, Word i, bool twisted = false) {
     Integer f = power(q, i);
     f -= (twisted && (i % 2 != 0)) ? -1 : 1;
     return f;
 }

 Integer product(const Integer& q, std::initializer_list<Word> exponents,
                 bool twisted = false) {
     Integer result = 1;
     for (Word i : exponents) result *= factor(q, i, twisted);
     return result;
 }

 Integer even_product(const Integer& q, Word n) {
     Integer result = 1;
     for (Word i = 1; i <= n; ++i) result *= factor(q, 2 * i);
     return result;
 }

 // Orders of the families of groups of Lie type.
 // As in the Scheme source: M. Aschbacher, Finite Group Theory,
 // Cambridge Studies in Advanced Mathematics 10, table 16.1, p. 251.
 // These functions evaluate order formulae; the enumeration below
 // is responsible for excluding nonsimple cases and known isomorphisms.

 // A conservative rank cap prevents overflow in the native exponent
 // expressions n*n, n*(n+1), n*(n-1) and 2*i. It is far beyond any rank
 // for which an exhaustive enumeration is practical.
 void check_rank(Word n, Word minimum = 1) {
     if (n < minimum) throw std::invalid_argument("Rank below valid minimum");
     if (n > 46340UL || static_cast<unsigned long long>(n) * n >
         static_cast<unsigned long long>(std::numeric_limits<int>::max())) {
         throw std::overflow_error("Rank too large for Orbiter exponent arithmetic");
     }
 }

 Integer order_an(Word n, const Integer& q) {
     check_rank(n);
     Integer value = power(q, n * (n + 1) / 2);
     for (Word i = 1; i <= n; ++i) value *= factor(q, i + 1);
     return e_quotient(value, gcd(Integer(n + 1), q - 1));
 }

 Integer order_bn(Word n, const Integer& q) {
     check_rank(n, 1);
     return e_quotient(power(q, n * n) * even_product(q, n),
                       gcd(Integer(2), q - 1));
 }

 Integer order_cn(Word n, const Integer& q) {
     return order_bn(n, q);
 }

 Integer order_dn(Word n, const Integer& q) {
     check_rank(n, 2);
     const Integer qn = power(q, n);
     return e_quotient(power(q, n * (n - 1)) * (qn - 1) *
                       even_product(q, n - 1),
                       gcd(Integer(4), qn - 1));
 }

 Integer order_e6(const Integer& q) {
     return e_quotient(power(q, 36) * product(q, {12, 9, 8, 6, 5, 2}),
                       gcd(Integer(3), q - 1));
 }

 Integer order_e7(const Integer& q) {
     return e_quotient(power(q, 63) * product(q, {18, 14, 12, 10, 8, 6, 2}),
                       gcd(Integer(2), q - 1));
 }

 Integer order_e8(const Integer& q) {
     return power(q, 120) * product(q, {30, 24, 20, 18, 14, 12, 8, 2});
 }

 Integer order_f4(const Integer& q) {
     return power(q, 24) * product(q, {12, 8, 6, 2});
 }

 Integer order_g2(const Integer& q) {
     return power(q, 6) * product(q, {6, 2});
 }

 Integer order_2an(Word n, const Integer& q) {
     check_rank(n, 1);
     Integer value = power(q, n * (n + 1) / 2);
     for (Word i = 1; i <= n; ++i) value *= factor(q, i + 1, true);
     return e_quotient(value, gcd(Integer(n + 1), q + 1));
 }

 // In the original notation q2 is the integer field-size parameter.
 Integer order_2b2(const Integer& q2) {
     const Integer q2_squared = power(q2, 2);
     return q2_squared * (q2_squared + 1) * (q2 - 1);
 }

 Integer order_2dn(Word n, const Integer& q) {
     check_rank(n, 2);
     const Integer qn = power(q, n);
     return e_quotient(power(q, n * (n - 1)) * (qn + 1) *
                       even_product(q, n - 1),
                       gcd(Integer(4), qn + 1));
 }

 Integer order_3d4(const Integer& q) {
     return power(q, 12) * (power(q, 8) + power(q, 4) + 1)
            * factor(q, 6) * factor(q, 2);
 }

 Integer order_2e6(const Integer& q) {
     return e_quotient(power(q, 36) * product(q, {12, 9, 8, 6, 5, 2}, true),
                       gcd(Integer(3), q + 1));
 }

 Integer order_2f4(const Integer& q2) {
     return power(q2, 12) * (power(q2, 6) + 1)
            * factor(q2, 4) * (power(q2, 3) + 1) * (q2 - 1);
 }

 Integer order_2g2(const Integer& q2) {
     return power(q2, 3) * (power(q2, 3) + 1) * (q2 - 1);
 }

 using RankOrder = std::function<Integer(Word, const Integer&)>;
 using FixedOrder = std::function<Integer(const Integer&)>;
 using Check = std::function<bool(Word, Word, Word)>;

 std::string lie_tag(const std::string& type, Word rank, const Integer& q,
                     Word tag_exponent) {
     return "(lie " + type + " " + std::to_string(rank) + " " +
            power(q, tag_exponent).str() + ")";
 }

 // Generalization of spew-single-loop and spew-double-loop.
 // max_rank == 0 means unbounded rank; divisor_cap == 0 means rank+1.
 // fixed_prime is nonzero only for Suzuki/Ree families; legacy mode
 // retains the Scheme traversal, including scanning rejected primes.
 void spew_family(const Integer& bound, const Continuation& cont,
                  const std::string& type, const RankOrder& order,
                  const Check& check, Word min_rank, Word max_rank,
                  Word tag_exponent, Word divisor_cap, Word fixed_prime,
                  bool legacy) {
     for (Word rank = min_rank; ; rank = next_word(rank)) {
         // If order = N/d with 1 <= d <= cap, then N >= order.
         // Once order >= bound*cap, N/cap >= bound. The undivided
         // numerators increase with field size, so no later field size
         // can give an order below bound. For the ranked families,
         // N(rank,2)/cap(rank) also increases with rank.
         // The original Scheme program instead stopped as soon as
         // order >= bound; varying central divisors can make that unsafe.
         const Integer cap = divisor_cap == 0 ? next_word(rank) : divisor_cap;
         const Integer stop = legacy ? bound : Integer(bound * cap);
         const Word first_prime = (!legacy && fixed_prime != 0) ? fixed_prime : 2;

         if (order(rank, Integer(first_prime)) >= stop) break;

         for (Word b = first_prime; ; b = next_word(b)) {
             if (!is_prime(b)) continue;
             Integer q = b;
             Integer ord = order(rank, q);

             // The first field size of this prime determines when to
             // stop searching the remaining primes.
             if (ord >= stop) break;

             for (Word e = 1; ; e = next_word(e)) {
                 if (ord >= stop) break;
                 if (ord < bound && check(rank, b, e)) {
                     cont(lie_tag(type, rank, q, tag_exponent), ord);
                 }
                 q *= b;
                 ord = order(rank, q);
             }

             if (!legacy && fixed_prime != 0) break;
         }

         if (max_rank != 0 && rank == max_rank) break;
     }
 }

 struct PrimePower {
     Word prime;
     Word exponent;
 };

 Integer from_factorization(std::initializer_list<PrimePower> factors) {
     Integer result = 1;
     for (const auto& f : factors) result *= power(Integer(f.prime), f.exponent);
     return result;
 }

 // Callback-based enumeration, preserving the original family sequence.
 void spew_simplegroups(const Integer& bound, const Continuation& cont,
                        bool legacy = false) {
     if (bound <= 0) return;
     for (Word k = 5; ; k = next_word(k)) {
         const Integer ord = e_quotient(fact(k), Integer(2));
         if (ord >= bound) break;
         cont("(alt " + std::to_string(k) + ")", ord);
     }

     const Check always = [](Word, Word, Word) { return true; };

     const auto ranked = [&](const std::string& type, const RankOrder& order,
                             Word min_rank, const Check& check, Word cap,
                             Word tag_exponent = 1) {
         spew_family(bound, cont, type, order, check, min_rank, 0,
                     tag_exponent, cap, 0, legacy);
     };

     const auto fixed = [&](const std::string& type, Word rank,
                            const FixedOrder& order, const Check& check,
                            Word cap, Word tag_exponent = 1,
                            Word fixed_prime = 0) {
         spew_family(bound, cont, type,
                     [&](Word, const Integer& q) { return order(q); },
                     check, rank, rank, tag_exponent, cap, fixed_prime, legacy);
     };

     const auto isolated = [&](const std::string& tag, const Integer& ord) {
         if (ord < bound) cont(tag, ord);
     };

     const auto sporadic = [&](const std::string& name,
                               std::initializer_list<PrimePower> factors) {
         isolated("(spor-" + name + ")", from_factorization(factors));
     };

     // Alternating groups already listed above; remove nonsimple groups
     // and duplicate isomorphic groups exactly as in the Scheme source.
     ranked("a", order_an, 1, [](Word l, Word b, Word e) {
         if (l == 1) return !((e == 1 && b <= 5) || (e == 2 && b <= 3));
         if (l == 2 || l == 3) return !(e == 1 && b == 2);
         return true;
     }, 0);

     ranked("b", order_bn, 2, [](Word, Word b, Word) {
         return b != 2;
     }, 2);

     ranked("c", order_cn, 2, [](Word l, Word b, Word e) {
         return l != 2 || (b == 2 && e >= 2);
     }, 2);

     ranked("d", order_dn, 4, always, 4);

     fixed("e", 6, order_e6, always, 3);
     fixed("e", 7, order_e7, always, 2);
     fixed("e", 8, order_e8, always, 1);
     fixed("f", 4, order_f4, always, 1);
     fixed("g", 2, order_g2, [](Word, Word b, Word e) {
         return !(b == 2 && e == 1);
     }, 1);

     ranked("2a", order_2an, 2, [](Word l, Word b, Word e) {
         return !(l <= 3 && b == 2 && e == 1);
     }, 0, 2);

     fixed("2b", 2, order_2b2, [](Word, Word b, Word e) {
         return b == 2 && e % 2 == 1 && e > 1;
     }, 1, 1, 2);

     ranked("2d", order_2dn, 4, always, 4, 2);
     fixed("3d", 4, order_3d4, always, 1, 3);
     fixed("2e", 6, order_2e6, always, 3, 2);

     fixed("2f", 4, order_2f4, [](Word, Word b, Word e) {
         return b == 2 && e % 2 == 1 && e > 1;
     }, 1, 1, 2);

     isolated("(tits 2f 4 2)", e_quotient(order_2f4(Integer(2)), Integer(2)));

     fixed("2g", 2, order_2g2, [](Word, Word b, Word e) {
         return b == 3 && e % 2 == 1 && e > 1;
     }, 1, 1, 3);

     // The 26 sporadic groups, in the original order and notation.
     // Each pair is {prime, exponent}.
     sporadic("m11", {{2,4},{3,2},{5,1},{11,1}});
     sporadic("m12", {{2,6},{3,3},{5,1},{11,1}});
     sporadic("m22", {{2,7},{3,2},{5,1},{7,1},{11,1}});
     sporadic("m23", {{2,7},{3,2},{5,1},{7,1},{11,1},{23,1}});
     sporadic("m24", {{2,10},{3,3},{5,1},{7,1},{11,1},{23,1}});
     sporadic("j1",  {{2,3},{3,1},{5,1},{7,1},{11,1},{19,1}});
     sporadic("j2",  {{2,7},{3,3},{5,2},{7,1}});
     sporadic("j3",  {{2,7},{3,5},{5,1},{17,1},{19,1}});
     sporadic("j4",  {{2,21},{3,3},{5,1},{7,1},{11,3},{23,1},{29,1},{31,1},{37,1},{43,1}});
     sporadic("hs",  {{2,9},{3,2},{5,3},{7,1},{11,1}});
     sporadic("mc",  {{2,7},{3,6},{5,3},{7,1},{11,1}});
     sporadic("sz",  {{2,13},{3,7},{5,2},{7,1},{11,1},{13,1}});
     sporadic("ly",  {{2,8},{3,7},{5,6},{7,1},{11,1},{31,1},{37,1},{67,1}});
     sporadic("he",  {{2,10},{3,3},{5,2},{7,3},{17,1}});
     sporadic("ru",  {{2,14},{3,3},{5,3},{7,1},{13,1},{29,1}});
     sporadic("on",  {{2,9},{3,4},{5,1},{7,3},{11,1},{19,1},{31,1}});
     sporadic("co3", {{2,10},{3,7},{5,3},{7,1},{11,1},{23,1}});
     sporadic("co2", {{2,18},{3,6},{5,3},{7,1},{11,1},{23,1}});
     sporadic("co1", {{2,21},{3,9},{5,4},{7,2},{11,1},{13,1},{23,1}});
     sporadic("f22", {{2,17},{3,9},{5,2},{7,1},{11,1},{13,1}});
     sporadic("f23", {{2,18},{3,13},{5,2},{7,1},{11,1},{13,1},{17,1},{23,1}});
     sporadic("f24", {{2,21},{3,16},{5,2},{7,3},{11,1},{13,1},{17,1},{23,1},{29,1}});
     sporadic("f3",  {{2,15},{3,10},{5,3},{7,2},{13,1},{19,1},{31,1}});
     sporadic("f5",  {{2,14},{3,6},{5,6},{7,1},{11,1},{19,1}});
     sporadic("f2",  {{2,41},{3,13},{5,6},{7,2},{11,1},{13,1},{17,1},{19,1},{23,1},{31,1},{47,1}});
     sporadic("f1",  {{2,46},{3,20},{5,9},{7,6},{11,2},{13,3},{17,1},{19,1},
                      {23,1},{29,1},{31,1},{41,1},{47,1},{59,1},{71,1}});
 }

 // Collect and sort; stable_sort preserves the Scheme insertion order
 // for different groups of the same order.
 std::vector<Group> simplegroups(const Integer& bound, bool legacy = false) {
     std::vector<Group> groups;
     spew_simplegroups(bound, [&](const std::string& tag, const Integer& order) {
         groups.push_back({tag, order});
     }, legacy);
     std::stable_sort(groups.begin(), groups.end(),
         [](const Group& a, const Group& b) { return a.order < b.order; });
     return groups;
 }

 void text_table(std::ostream& out, const Integer& bound, bool legacy = false) {
     for (const auto& group : simplegroups(bound, legacy)) {
         out << group.tag << '\t' << group.order << '\n';
     }
 }

 // Equivalent to the original html-table procedure.
 void html_table(std::ostream& out, const Integer& bound, bool legacy = false) {
     const auto groups = simplegroups(bound, legacy);
     out << "<table>\n";
     for (const auto& group : groups) {
         out << "<tr><td>" << group.tag << "</td><td>" << group.order
             << "</td></tr>\n";
     }
     out << "</table>\n";
 }
 
 
 void csv_table(std::ostream& out, const Integer& bound, bool legacy = false) {
     const auto groups = simplegroups(bound, legacy);
	 
	 std::string fname = "finite_simple_groups_" + bound.str() + ".csv";
	 
	 std::ofstream fp(fname);
     fp << "Row,Description,Order\n";
	 int cnt = 0;
	 
     for (const auto& group : groups) {
         fp << cnt << ",\"" << group.tag << "\"," << group.order
             << "\n";
			cnt++;
     }
     fp << "END\n";
 }


 void require(bool condition, const std::string& message) {
     if (!condition) throw std::runtime_error("Self-test failed: " + message);
 }

 void self_test() {
     // Exercise deep copy, move, self-assignment, signed arithmetic and
     // import/export to native Orbiter objects as well as the group formulas.
     const Integer big("123456789012345678901234567890");
     Integer copy(big);
     copy += 1;
     require(big.str() == "123456789012345678901234567890", "deep copy");
     require(copy.str() == "123456789012345678901234567891", "addition");
     Integer moved(std::move(copy));
     require(moved == big + 1 && copy == 0, "move construction");
     moved = moved;
     require(moved == big + 1, "self assignment");
     Integer* self = &moved;
     moved = std::move(*self);
     require(moved == big + 1, "self move assignment");
     NativeInteger native;
     big.copy_to(native);
     require(Integer(native) == big, "native import/export");
     require(Integer(-7) - Integer(-10) == 3, "signed subtraction");
     require(e_quotient(Integer(-42), Integer(7)) == -6, "signed quotient");
     require(gcd(Integer(-27), Integer(36)) == 9, "signed gcd");
     require(fact(0) == 1 && power(Integer(2), 0) == 1, "zero exponents");
     require(Integer(std::numeric_limits<unsigned long>::max()).str() ==
             std::to_string(std::numeric_limits<unsigned long>::max()), "unsigned conversion");
     require(Integer(std::numeric_limits<long>::min()).str() ==
             std::to_string(std::numeric_limits<long>::min()), "LONG_MIN conversion");
     bool rejected = false;
     try { (void)e_quotient(Integer(10), Integer(3)); }
     catch (const std::domain_error&) { rejected = true; }
     require(rejected, "reject inexact quotient");
     require(order_an(1, Integer(7)) == 168, "PSL(2,7)");
     require(order_an(2, Integer(4)) == 20160, "PSL(3,4)");
     require(order_bn(2, Integer(3)) == 25920, "PSp(4,3)");
     require(order_cn(2, Integer(4)) == 979200, "PSp(4,4)");
     require(order_2an(2, Integer(3)) == 6048, "PSU(3,3)");
     require(order_2b2(Integer(8)) == 29120, "Suzuki group");
     require(order_2f4(Integer(2)) == 35942400, "full 2F4(2)");
     require(order_2g2(Integer(27)) == 10073444472UL, "Ree group");
     require(simplegroups(Integer(60)).empty(), "strict order bound");
     const auto groups = simplegroups(Integer(1000));
     const std::vector<Group> expected = {
         {"(alt 5)", 60}, {"(lie a 1 7)", 168}, {"(lie a 1 8)", 504},
         {"(alt 6)", 360}, {"(lie a 1 11)", 660}
     };
     // Sort reference values here so the assertion also checks actual order.
     auto sorted_expected = expected;
     std::stable_sort(sorted_expected.begin(), sorted_expected.end(),
         [](const Group& a, const Group& b) { return a.order < b.order; });
     require(groups.size() == sorted_expected.size(), "groups below 1000");
     for (std::size_t i = 0; i < groups.size(); ++i) {
         require(groups[i].tag == sorted_expected[i].tag &&
                 groups[i].order == sorted_expected[i].order, "small group list");
     }

     // Same order does not imply isomorphism: A_8 and PSL(3,4).
     const auto equal_order = simplegroups(Integer(20161));
     int equal_count = 0;
     for (const auto& g : equal_order) {
         if (g.order == 20160) {
             ++equal_count;
             require(g.tag == "(alt 8)" || g.tag == "(lie a 2 4)",
                     "distinct equal-order groups");
         }
     }
     require(equal_count == 2, "retain equal-order groups");

     // Regression test for the original search's early stopping condition.
     const Integer bound("6000000000");
     const auto modern = simplegroups(bound);
     const auto old = simplegroups(bound, true);
     const auto has_tag = [](const std::vector<Group>& gs, const std::string& tag) {
         return std::any_of(gs.begin(), gs.end(), [&](const Group& g) {
             return g.tag == tag;
         });
     };
     require(order_an(2, Integer(17)) >= bound, "PSL(3,17) above bound");
     require(order_an(2, Integer(19)) < bound, "PSL(3,19) below bound");
     require(has_tag(modern, "(lie a 2 19)"), "corrected enumeration");
     require(!has_tag(old, "(lie a 2 19)"), "legacy enumeration");

     const Integer monster = from_factorization({
         {2,46},{3,20},{5,9},{7,6},{11,2},{13,3},{17,1},{19,1},{23,1},
         {29,1},{31,1},{41,1},{47,1},{59,1},{71,1}});
     require(monster == Integer("808017424794512875886459904961710757005754368000000000"),
             "arbitrary-precision Monster order");
 }

 } // namespace simple_groups

 #ifndef SIMPLE_GROUPS_NO_MAIN
 namespace {

 // Orbiter's session constructor/destructor print status information to
 // std::cout. Redirect just these messages so text/HTML stdout is clean.
 class RedirectSessionOutput {
     std::streambuf* prior_;
 public:
     RedirectSessionOutput() : prior_(std::cout.rdbuf(std::cerr.rdbuf())) {}
     ~RedirectSessionOutput() { std::cout.rdbuf(prior_); }
     RedirectSessionOutput(const RedirectSessionOutput&) = delete;
     RedirectSessionOutput& operator=(const RedirectSessionOutput&) = delete;
 };

 class StandaloneSession {
     using Session = orbiter::layer1_foundations::miscellaneous::orbiter_kernel_system::orbiter_session;
     std::unique_ptr<Session> session_;
 public:
     StandaloneSession() {
         RedirectSessionOutput redirect;
         session_ = std::make_unique<Session>();
     }
     ~StandaloneSession() {
         RedirectSessionOutput redirect;
         session_.reset();
     }
 };

 void usage(std::ostream& out, const char* program) {
     out << "Usage: " << program << " [--html] [--legacy] BOUND\n"
         << "       " << program << " --self-test\n"
         << "List nonabelian finite simple groups of order strictly below BOUND.\n"
         << "BOUND must be a nonnegative decimal integer.\n"
         << "--html     output an HTML table instead of tab-separated text\n"
         << "--legacy   use the original Scheme enumeration stopping rule\n";
 }

 } // namespace

 int main(int argc, char* argv[]) {
     using namespace simple_groups;
     try {
         bool html = false;
         bool legacy = false;
         bool have_bound = false;
         std::string bound_text;
         for (int i = 1; i < argc; ++i) {
             const std::string arg = argv[i];
             if (arg == "--help" || arg == "-h") {
                 usage(std::cout, argv[0]);
                 return 0;
             }
             if (arg == "--self-test" && argc == 2) {
                 StandaloneSession session;
                 self_test();
                 std::cout << "All self-tests passed.\n";
                 return 0;
             }
             if (arg == "--html") {
                 html = true;
             } else if (arg == "--legacy") {
                 legacy = true;
             } else if (!have_bound && !arg.empty() &&
                        arg.find_first_not_of("0123456789") == std::string::npos) {
                 bound_text = arg;
                 have_bound = true;
             } else {
                 throw std::invalid_argument("Unrecognized argument: " + arg);
             }
         }
         if (!have_bound) {
             usage(std::cerr, argv[0]);
             return 1;
         }
         StandaloneSession session;
         const Integer bound(bound_text);
         if (html) html_table(std::cout, bound, legacy);
         else text_table(std::cout, bound, legacy);
		 csv_table(std::cout, bound, legacy);
     } catch (const std::exception& ex) {
         std::cerr << "Error: " << ex.what() << '\n';
         return 1;
     }
     return 0;
 }
 #endif
