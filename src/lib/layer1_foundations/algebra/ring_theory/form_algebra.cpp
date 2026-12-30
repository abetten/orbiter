/*
 * form_algebra.cpp
 *
 * Arithmetic with homogeneous polynomials of arbitrary degree.
 *
 * multiply_forms: product of two homogeneous polynomials.
 *
 * Formula: if
 *     f = sum_i a_i * x^{A_i}   (degree m)
 *     g = sum_j b_j * x^{B_j}   (degree n)
 * where A_i and B_j are exponent vectors, then
 *     f * g = sum_{i,j} a_i * b_j * x^{A_i + B_j}   (degree m + n).
 *
 * divide_forms_exactly: exact division.
 * Let LT(f) be the lexicographically largest term of f.
 * If f = g * h then LT(f) = LT(g) * LT(h), so the largest term of h is
 *     t = LT(f) / LT(g).
 * Replace f by f - t * g and repeat. If f becomes 0, the division is exact.
 * If LT(g) does not divide LT(f), then g does not divide f.
 *
 * divide_out_linear_form: splits off a linear factor.
 * Let l be a linear form. Every form f != 0 can be written as
 *     f = l^e * h, where l does not divide h.
 * To find e and h, divide by l until the division is no longer exact.
 */

#include "../../foundations.h"

using namespace std;


namespace orbiter {
namespace layer1_foundations {
namespace algebra {
namespace ring_theory {


form_algebra::form_algebra()
{
	Record_birth();
}

form_algebra::~form_algebra()
{
	Record_death();
}

void form_algebra::multiply_forms(
		homogeneous_polynomial_domain *Poly_f, int *f,
		homogeneous_polynomial_domain *Poly_g, int *g,
		homogeneous_polynomial_domain *Poly_h, int *h,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	algebra::field_theory::finite_field *F = Poly_f->get_F();
	int nb_vars = Poly_f->nb_variables;
	int *exponents;
	int i, j, u, c, idx;

	if (f_v) {
		cout << "form_algebra::multiply_forms" << endl;
	}

	// check the input:
	if (Poly_g->get_F() != F || Poly_h->get_F() != F) {
		cout << "form_algebra::multiply_forms "
				"the forms must be over the same field" << endl;
		exit(1);
	}
	if (Poly_g->nb_variables != nb_vars || Poly_h->nb_variables != nb_vars) {
		cout << "form_algebra::multiply_forms "
				"the number of variables must agree" << endl;
		exit(1);
	}
	if (Poly_h->degree != Poly_f->degree + Poly_g->degree) {
		cout << "form_algebra::multiply_forms "
				"the degree of the product must be "
				<< Poly_f->degree + Poly_g->degree << endl;
		exit(1);
	}

	exponents = NEW_int(nb_vars);
	Int_vec_zero(h, Poly_h->get_nb_monomials());

	for (i = 0; i < Poly_f->get_nb_monomials(); i++) {
		if (f[i] == 0) {
			continue;
		}
		for (j = 0; j < Poly_g->get_nb_monomials(); j++) {
			if (g[j] == 0) {
				continue;
			}

			// multiply the coefficients, add the exponents:
			c = F->mult(f[i], g[j]);
			for (u = 0; u < nb_vars; u++) {
				exponents[u] = Poly_f->get_monomial(i, u)
						+ Poly_g->get_monomial(j, u);
			}

			// collect equal monomials:
			idx = Poly_h->index_of_monomial(exponents);
			h[idx] = F->add(h[idx], c);
		}
	}

	FREE_int(exponents);
	if (f_v) {
		cout << "form_algebra::multiply_forms done" << endl;
	}
}

int form_algebra::leading_monomial(
		homogeneous_polynomial_domain *Poly, int *f)
// The orderings of Orbiter (t_PART for example) cannot be used here,
// because they need not be compatible with multiplication.
{
	int i, u, d;
	int best = -1;

	for (i = 0; i < Poly->get_nb_monomials(); i++) {
		if (f[i] == 0) {
			continue;
		}
		if (best == -1) {
			best = i;
			continue;
		}
		for (u = 0; u < Poly->nb_variables; u++) {
			d = Poly->get_monomial(i, u) - Poly->get_monomial(best, u);
			if (d > 0) {
				best = i;
			}
			if (d != 0) {
				break;
			}
		}
	}
	return best;
}

int form_algebra::divide_forms_exactly(
		homogeneous_polynomial_domain *Poly_f, int *f,
		homogeneous_polynomial_domain *Poly_g, int *g,
		homogeneous_polynomial_domain *Poly_h, int *h,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	algebra::field_theory::finite_field *F = Poly_f->get_F();
	int nb_vars = Poly_f->nb_variables;
	int *r; // what is left of f
	int *quotient; // exponents of t = LT(r) / LT(g)
	int *exponents;
	int lead_r, lead_g, lead_g_inv;
	int j, u, c, idx;
	int f_exact = true;

	if (f_v) {
		cout << "form_algebra::divide_forms_exactly" << endl;
	}

	// check the input:
	if (Poly_g->get_F() != F || Poly_h->get_F() != F) {
		cout << "form_algebra::divide_forms_exactly "
				"the forms must be over the same field" << endl;
		exit(1);
	}
	if (Poly_g->nb_variables != nb_vars || Poly_h->nb_variables != nb_vars) {
		cout << "form_algebra::divide_forms_exactly "
				"the number of variables must agree" << endl;
		exit(1);
	}
	if (Poly_h->degree != Poly_f->degree - Poly_g->degree) {
		cout << "form_algebra::divide_forms_exactly "
				"the degree of the quotient must be "
				<< Poly_f->degree - Poly_g->degree << endl;
		exit(1);
	}
	lead_g = leading_monomial(Poly_g, g);
	if (lead_g == -1) {
		cout << "form_algebra::divide_forms_exactly "
				"division by zero" << endl;
		exit(1);
	}
	lead_g_inv = F->inverse(g[lead_g]);

	r = NEW_int(Poly_f->get_nb_monomials());
	quotient = NEW_int(nb_vars);
	exponents = NEW_int(nb_vars);
	Int_vec_copy(f, r, Poly_f->get_nb_monomials());
	Int_vec_zero(h, Poly_h->get_nb_monomials());

	while ((lead_r = leading_monomial(Poly_f, r)) != -1) {

		// t = LT(r) / LT(g):
		for (u = 0; u < nb_vars; u++) {
			quotient[u] = Poly_f->get_monomial(lead_r, u)
					- Poly_g->get_monomial(lead_g, u);
			if (quotient[u] < 0) {
				f_exact = false;
			}
		}
		if (!f_exact) {
			break;
		}
		c = F->mult(r[lead_r], lead_g_inv);
		h[Poly_h->index_of_monomial(quotient)] = c;

		// r := r - t * g
		for (j = 0; j < Poly_g->get_nb_monomials(); j++) {
			if (g[j] == 0) {
				continue;
			}
			for (u = 0; u < nb_vars; u++) {
				exponents[u] = quotient[u] + Poly_g->get_monomial(j, u);
			}
			idx = Poly_f->index_of_monomial(exponents);
			r[idx] = F->add(r[idx], F->negate(F->mult(c, g[j])));
		}
	}
	if (!f_exact) {
		Int_vec_zero(h, Poly_h->get_nb_monomials());
	}

	FREE_int(r);
	FREE_int(quotient);
	FREE_int(exponents);
	if (f_v) {
		cout << "form_algebra::divide_forms_exactly done, "
				"f_exact=" << f_exact << endl;
	}
	return f_exact;
}

int form_algebra::divide_out_linear_form(
		homogeneous_polynomial_domain **Poly,
		int deg_f, int *f, int *l,
		int *h, int &deg_h,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	algebra::field_theory::finite_field *F = Poly[1]->get_F();
	int nb_vars = Poly[1]->nb_variables;
	int N = Poly[deg_f]->get_nb_monomials();
	int *quotient;
	int e, i, c, lead;

	if (f_v) {
		cout << "form_algebra::divide_out_linear_form" << endl;
	}

	// check the input:
	if (leading_monomial(Poly[deg_f], f) == -1) {
		cout << "form_algebra::divide_out_linear_form "
				"f must not be zero" << endl;
		exit(1);
	}
	lead = leading_monomial(Poly[1], l);
	if (lead == -1) {
		cout << "form_algebra::divide_out_linear_form "
				"l must not be zero" << endl;
		exit(1);
	}

	quotient = NEW_int(N);
	Int_vec_copy(f, h, N);
	deg_h = deg_f;
	e = 0;

	// divide by l as long as the division is exact:
	while (deg_h > 1) {
		if (!divide_forms_exactly(
				Poly[deg_h], h, Poly[1], l, Poly[deg_h - 1], quotient,
				0 /* verbose_level */)) {
			break;
		}
		deg_h--;
		e++;
		Int_vec_copy(quotient, h, Poly[deg_h]->get_nb_monomials());
	}

	// If h is linear, then l divides h if and only if h = c * l.
	// The quotient c is a constant. There is no ring of degree 0 in Orbiter,
	// so this case is treated separately:
	if (deg_h == 1) {
		c = F->mult(h[lead], F->inverse(l[lead]));
		for (i = 0; i < nb_vars; i++) {
			if (h[i] != F->mult(c, l[i])) {
				break;
			}
		}
		if (i == nb_vars) {
			deg_h = 0;
			e++;
			h[0] = c;
		}
	}

	// clear the unused part of h:
	for (i = (deg_h ? Poly[deg_h]->get_nb_monomials() : 1); i < N; i++) {
		h[i] = 0;
	}

	FREE_int(quotient);
	if (f_v) {
		cout << "form_algebra::divide_out_linear_form done, "
				"e=" << e << " deg_h=" << deg_h << endl;
	}
	return e;
}


}}}}
