/*
 * resultant_domain.cpp
 *
 * Resultant and discriminant, see
 * W. Burau, Algebraische Kurven und Flaechen I, Introduction A and Section 13.
 */





#include "../../foundations.h"


using namespace std;


namespace orbiter {
namespace layer1_foundations {
namespace algebra {
namespace ring_theory {


resultant_domain::resultant_domain()
{
	Record_birth();
	F = NULL;
	FX = NULL;
}

resultant_domain::~resultant_domain()
{
	Record_death();
	if (FX) {
		FREE_OBJECT(FX);
	}
}

void resultant_domain::init(
		algebra::field_theory::finite_field *F,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "resultant_domain::init" << endl;
	}
	resultant_domain::F = F;
	FX = NEW_OBJECT(unipoly_domain);
	FX->init_basic(F, verbose_level);
	if (f_v) {
		cout << "resultant_domain::init done" << endl;
	}
}

void resultant_domain::Sylvester_matrix(
		int *f, int m, int *g, int n,
		int *&M, int verbose_level)
// f[m + 1], g[n + 1], highest degree first.
// M[(m + n) * (m + n)]
{
	int f_v = (verbose_level >= 1);
	int N = m + n;
	int i, j, h;

	if (f_v) {
		cout << "resultant_domain::Sylvester_matrix "
				"m=" << m << " n=" << n << endl;
	}
	if (m < 0 || n < 0) {
		cout << "resultant_domain::Sylvester_matrix "
				"the degrees must not be negative" << endl;
		exit(1);
	}
	M = NEW_int(N * N);
	Int_vec_zero(M, N * N);

	// n shifted rows with the coefficients of f:
	for (i = 0; i < n; i++) {
		for (h = 0; h <= m; h++) {
			M[i * N + i + h] = f[h];
		}
	}

	// m shifted rows with the coefficients of g:
	for (j = 0; j < m; j++) {
		for (h = 0; h <= n; h++) {
			M[(n + j) * N + j + h] = g[h];
		}
	}
	if (f_v) {
		Int_matrix_print(M, N, N);
		cout << "resultant_domain::Sylvester_matrix done" << endl;
	}
}

int resultant_domain::resultant(
		int *f, int m, int *g, int n,
		int verbose_level)
// f[m + 1], g[n + 1], highest degree first.
// m and n are the formal degrees: if both f[0] and g[0] are zero,
// the resultant is zero even if there is no common root.
{
	int f_v = (verbose_level >= 1);
	int *M;
	int r;

	if (f_v) {
		cout << "resultant_domain::resultant" << endl;
	}
	Sylvester_matrix(f, m, g, n, M, verbose_level - 1);
	if (m + n == 0) {
		r = 1;
	}
	else {
		r = F->Linear_algebra->matrix_determinant(
				M, m + n, 0 /* verbose_level */);
	}
	FREE_int(M);
	if (f_v) {
		cout << "resultant_domain::resultant done, r=" << r << endl;
	}
	return r;
}

int resultant_domain::discriminant(
		int *f, int m, int verbose_level)
// f[m + 1], highest degree first, f[0] != 0, m >= 1.
// D(f) = (-1)^{m(m-1)/2} / f[0] * R(f, f').
// The derivative is taken with formal degree m - 1,
// so the formula remains valid if the characteristic divides m.
{
	int f_v = (verbose_level >= 1);
	int *df;
	int i, r;

	if (f_v) {
		cout << "resultant_domain::discriminant" << endl;
	}
	if (m < 1) {
		cout << "resultant_domain::discriminant "
				"the degree must be at least one" << endl;
		exit(1);
	}
	if (f[0] == 0) {
		cout << "resultant_domain::discriminant "
				"the leading coefficient must be nonzero" << endl;
		exit(1);
	}
	df = NEW_int(m);
	for (i = 0; i < m; i++) {
		df[i] = F->mult((m - i) % F->p, f[i]);
	}
	r = resultant(f, m, df, m - 1, verbose_level - 1);
	r = F->mult(r, F->inverse(f[0]));
	if ((m * (m - 1) / 2) % 2) {
		r = F->negate(r);
	}
	FREE_int(df);
	if (f_v) {
		cout << "resultant_domain::discriminant done, r=" << r << endl;
	}
	return r;
}

void resultant_domain::determinant_Bareiss(
		unipoly_object *M, int N,
		unipoly_object &det, int verbose_level)
// Fraction-free elimination over F[t]. M[N * N] is not changed.
// det must be a valid object, it will be overwritten.
{
	int f_v = (verbose_level >= 1);
	unipoly_object *A;
	unipoly_object prev, p1, p2, p3, r;
	int i, j, k, h;
	int f_negate = false;
	int f_zero = false;

	if (f_v) {
		cout << "resultant_domain::determinant_Bareiss N=" << N << endl;
	}

	A = NEW_OBJECTS(unipoly_object, N * N);
	for (i = 0; i < N * N; i++) {
		FX->create_object_by_rank(A[i], 0, 0 /* verbose_level */);
		if (!FX->is_zero(M[i])) {
			FX->assign(M[i], A[i], 0 /* verbose_level */);
		}
	}
	FX->create_object_by_rank(prev, 1, 0 /* verbose_level */);
	FX->create_object_by_rank(p1, 0, 0 /* verbose_level */);
	FX->create_object_by_rank(p2, 0, 0 /* verbose_level */);
	FX->create_object_by_rank(p3, 0, 0 /* verbose_level */);
	FX->create_object_by_rank(r, 0, 0 /* verbose_level */);

	for (k = 0; k < N - 1; k++) {

		// find a nonzero pivot in column k:
		for (h = k; h < N; h++) {
			if (!FX->is_zero(A[h * N + k])) {
				break;
			}
		}
		if (h == N) {
			f_zero = true;
			break;
		}
		if (h != k) {
			for (j = 0; j < N; j++) {
				unipoly_object tmp = A[k * N + j];
				A[k * N + j] = A[h * N + j];
				A[h * N + j] = tmp;
			}
			f_negate = !f_negate;
		}

		// A[i,j] := (A[i,j] * A[k,k] - A[i,k] * A[k,j]) / prev
		for (i = k + 1; i < N; i++) {
			for (j = k + 1; j < N; j++) {
				FX->mult(A[i * N + j], A[k * N + k], p1, 0 /* verbose_level */);
				FX->mult(A[i * N + k], A[k * N + j], p2, 0 /* verbose_level */);
				FX->negate(p2);
				FX->add(p1, p2, p3);
				FX->division_with_remainder(
						p3, prev, A[i * N + j], r, 0 /* verbose_level */);
				if (!FX->is_zero(r)) {
					cout << "resultant_domain::determinant_Bareiss "
							"the division is not exact" << endl;
					exit(1);
				}
			}
		}
		FX->assign(A[k * N + k], prev, 0 /* verbose_level */);
	}

	FX->delete_object(det);
	if (f_zero) {
		FX->create_object_by_rank(det, 0, 0 /* verbose_level */);
	}
	else if (N == 0) {
		FX->create_object_by_rank(det, 1, 0 /* verbose_level */);
	}
	else {
		FX->create_object_by_rank(det, 0, 0 /* verbose_level */);
		FX->assign(A[N * N - 1], det, 0 /* verbose_level */);
		if (f_negate) {
			FX->negate(det);
		}
	}

	for (i = 0; i < N * N; i++) {
		FX->delete_object(A[i]);
	}
	FREE_OBJECTS(A);
	FX->delete_object(prev);
	FX->delete_object(p1);
	FX->delete_object(p2);
	FX->delete_object(p3);
	FX->delete_object(r);
	if (f_v) {
		cout << "resultant_domain::determinant_Bareiss done" << endl;
	}
}

int resultant_domain::center_is_on_curve(
		homogeneous_polynomial_domain *Poly, int *f)
// Tests if the center of projection (0,0,1) lies on the curve f = 0.
{
	int pt[3] = {0, 0, 1};

	return Poly->evaluate_at_a_point(f, pt) == 0;
}

void resultant_domain::ternary_form_coefficients(
		homogeneous_polynomial_domain *Poly, int *f,
		unipoly_object *&C, int verbose_level)
// Writes f(1,t,x2) as a polynomial in x2 with coefficients in F[t].
// C[degree + 1], highest power of x2 first.
{
	int f_v = (verbose_level >= 1);
	int i, h;

	if (f_v) {
		cout << "resultant_domain::ternary_form_coefficients" << endl;
	}
	if (Poly->nb_variables != 3) {
		cout << "resultant_domain::ternary_form_coefficients "
				"need three variables" << endl;
		exit(1);
	}
	C = NEW_OBJECTS(unipoly_object, Poly->degree + 1);
	for (h = 0; h <= Poly->degree; h++) {
		// the coefficient of x2^{degree - h} is a binary form of degree h:
		FX->create_object_of_degree(C[h], h);
	}
	for (i = 0; i < Poly->get_nb_monomials(); i++) {
		h = Poly->degree - Poly->get_monomial(i, 2);
		FX->s_i(C[h], Poly->get_monomial(i, 1)) = f[i];
	}
	if (f_v) {
		cout << "resultant_domain::ternary_form_coefficients done" << endl;
	}
}

void resultant_domain::eliminant(
		homogeneous_polynomial_domain *Poly_f, int *f,
		homogeneous_polynomial_domain *Poly_g, int *g,
		int *&R, int &deg_R, int verbose_level)
// Eliminates x2 from two ternary forms of degrees m and n.
// deg_R = m * n, R[deg_R + 1],
// R[i] is the coefficient of x0^{m * n - i} * x1^i.
// R is the zero form if the curves have a common component
// or if (0,0,1) lies on both curves, see center_is_on_curve().
{
	int f_v = (verbose_level >= 1);
	int m = Poly_f->degree;
	int n = Poly_g->degree;
	int N = m + n;
	int i, j, h;
	unipoly_object *Cf;
	unipoly_object *Cg;
	unipoly_object *M;
	unipoly_object det;

	if (f_v) {
		cout << "resultant_domain::eliminant "
				"m=" << m << " n=" << n << endl;
	}
	check_ternary_forms(Poly_f, Poly_g);
	if (f_v && (center_is_on_curve(Poly_f, f) || center_is_on_curve(Poly_g, g))) {
		cout << "resultant_domain::eliminant "
				"Warning: the point (0,0,1) lies on one of the curves, "
				"a change of coordinates is needed" << endl;
	}

	ternary_form_coefficients(Poly_f, f, Cf, verbose_level - 1);
	ternary_form_coefficients(Poly_g, g, Cg, verbose_level - 1);

	// the Sylvester matrix over F[t]:
	M = NEW_OBJECTS(unipoly_object, N * N);
	for (i = 0; i < N * N; i++) {
		FX->create_object_by_rank(M[i], 0, 0 /* verbose_level */);
	}
	for (i = 0; i < n; i++) {
		for (h = 0; h <= m; h++) {
			FX->assign(Cf[h], M[i * N + i + h], 0 /* verbose_level */);
		}
	}
	for (j = 0; j < m; j++) {
		for (h = 0; h <= n; h++) {
			FX->assign(Cg[h], M[(n + j) * N + j + h], 0 /* verbose_level */);
		}
	}

	FX->create_object_by_rank(det, 0, 0 /* verbose_level */);
	determinant_Bareiss(M, N, det, verbose_level - 1);

	// homogenize to degree m * n:
	deg_R = m * n;
	R = NEW_int(deg_R + 1);
	Int_vec_zero(R, deg_R + 1);
	for (i = 0; i <= FX->get_degree(det); i++) {
		if (FX->s_i(det, i) == 0) {
			continue;
		}
		if (i > deg_R) {
			cout << "resultant_domain::eliminant "
					"the degree of the determinant is too large" << endl;
			exit(1);
		}
		R[i] = FX->s_i(det, i);
	}

	FX->delete_object(det);
	for (i = 0; i < N * N; i++) {
		FX->delete_object(M[i]);
	}
	FREE_OBJECTS(M);
	for (h = 0; h <= m; h++) {
		FX->delete_object(Cf[h]);
	}
	FREE_OBJECTS(Cf);
	for (h = 0; h <= n; h++) {
		FX->delete_object(Cg[h]);
	}
	FREE_OBJECTS(Cg);
	if (f_v) {
		cout << "resultant_domain::eliminant R=";
		Int_vec_print(cout, R, deg_R + 1);
		cout << endl;
		cout << "resultant_domain::eliminant done" << endl;
	}
}

int resultant_domain::evaluate_binary_form(
		int *R, int deg_R, int x0, int x1)
// R[deg_R + 1], R[i] is the coefficient of x0^{deg_R - i} * x1^i.
{
	int i, a, x0_power;

	// Horner's scheme in x1:
	a = 0;
	x0_power = 1;
	for (i = deg_R; i >= 0; i--) {
		a = F->add(F->mult(a, x1), F->mult(R[i], x0_power));
		x0_power = F->mult(x0_power, x0);
	}
	return a;
}

int resultant_domain::find_center_of_projection(
		homogeneous_polynomial_domain *Poly_f, int *f,
		homogeneous_polynomial_domain *Poly_g, int *g,
		int *Pts, int nb_pts,
		int *center, int verbose_level)
// Looks for a point center[3] of PG(2,q) which lies on neither curve,
// and such that no line through the center contains two of the given points
// Pts[nb_pts * 3]. The point (0,0,1) is preferred.
// Returns false if there is no such point.
{
	int f_v = (verbose_level >= 1);
	long int q = F->q;
	long int nb_points = q * q + q + 1;
	long int a;
	int M[9];
	int i, j;
	int f_found = false;

	if (f_v) {
		cout << "resultant_domain::find_center_of_projection" << endl;
	}
	if (q > 46340) {
		// q * q must be less than 2^31
		cout << "resultant_domain::find_center_of_projection "
				"the field is too large, need q <= 46340" << endl;
		exit(1);
	}
	for (a = 0; a < nb_points && !f_found; a++) {

		// the points (x,y,1), then (x,1,0), then (1,0,0):
		center[0] = (a < q * q) ? a % q : ((a < q * q + q) ? a - q * q : 1);
		center[1] = (a < q * q) ? a / q : ((a < q * q + q) ? 1 : 0);
		center[2] = (a < q * q) ? 1 : 0;

		if (Poly_f->evaluate_at_a_point(f, center) == 0
				|| Poly_g->evaluate_at_a_point(g, center) == 0) {
			continue;
		}

		// is the center on a line which joins two of the points?
		f_found = true;
		for (i = 0; i < nb_pts && f_found; i++) {
			for (j = i + 1; j < nb_pts; j++) {
				Int_vec_copy(Pts + i * 3, M, 3);
				Int_vec_copy(Pts + j * 3, M + 3, 3);
				Int_vec_copy(center, M + 6, 3);
				if (F->Linear_algebra->matrix_determinant(
						M, 3, 0 /* verbose_level */) == 0) {
					f_found = false;
					break;
				}
			}
		}
	}
	if (f_v) {
		cout << "resultant_domain::find_center_of_projection done, "
				"f_found=" << f_found << endl;
	}
	return f_found;
}

void resultant_domain::eliminant_from_center(
		homogeneous_polynomial_domain *Poly_f, int *f,
		homogeneous_polynomial_domain *Poly_g, int *g,
		int *center, int *T,
		int *&R, int &deg_R, int verbose_level)
// Computes an invertible matrix T[3 * 3] whose last row is center[3],
// and the eliminant of f(x * T) and g(x * T),
// where x = (x0,x1,x2) is a row vector.
{
	int f_v = (verbose_level >= 1);
	int *f1;
	int *g1;
	int pivot, i, h;

	if (f_v) {
		cout << "resultant_domain::eliminant_from_center" << endl;
	}

	// T = two unit vectors, followed by the center:
	for (pivot = 2; center[pivot] == 0; pivot--) {
	}
	Int_vec_zero(T, 9);
	h = 0;
	for (i = 0; i < 3; i++) {
		if (i != pivot) {
			T[h * 3 + i] = 1;
			h++;
		}
	}
	Int_vec_copy(center, T + 6, 3);

	f1 = NEW_int(Poly_f->get_nb_monomials());
	g1 = NEW_int(Poly_g->get_nb_monomials());
	if (center[0] == 0 && center[1] == 0) {
		// T is the identity matrix:
		Int_vec_copy(f, f1, Poly_f->get_nb_monomials());
		Int_vec_copy(g, g1, Poly_g->get_nb_monomials());
	}
	else {
		if (Poly_f->degree > 12 || Poly_g->degree > 12) {
			// substitute_linear needs a table of size 3^degree,
			// which is not created if it has more than one million entries
			cout << "resultant_domain::eliminant_from_center "
					"the change of coordinates is limited to degree 12" << endl;
			exit(1);
		}
		Poly_f->substitute_linear(f, f1, T, 0 /* verbose_level */);
		Poly_g->substitute_linear(g, g1, T, 0 /* verbose_level */);
	}
	eliminant(Poly_f, f1, Poly_g, g1, R, deg_R, verbose_level - 1);
	FREE_int(f1);
	FREE_int(g1);

	if (f_v) {
		cout << "resultant_domain::eliminant_from_center done" << endl;
	}
}

void resultant_domain::common_points(
		homogeneous_polynomial_domain *Poly_f, int *f,
		homogeneous_polynomial_domain *Poly_g, int *g,
		int *T, int *R, int deg_R,
		int *&Pts, int *&Roots, int &nb_pts, int verbose_level)
// Computes the common points of the two curves over F
// from the eliminant R, computed by eliminant_from_center().
// R must not be zero.
// Pts[nb_pts * 3], the points are normalized.
// Roots[nb_pts] is the root of R to which the point projects:
// a stands for (1,a), and q stands for (0,1).
{
	int f_v = (verbose_level >= 1);
	int q = F->q;
	int y[3], pt[3];
	int a, z;

	if (f_v) {
		cout << "resultant_domain::common_points" << endl;
	}
	// By Bezout, there are at most deg_R common points:
	Pts = NEW_int(deg_R * 3);
	Roots = NEW_int(deg_R);
	nb_pts = 0;
	for (a = 0; a <= q; a++) {
		y[0] = (a < q) ? 1 : 0;
		y[1] = (a < q) ? a : 1;
		if (evaluate_binary_form(R, deg_R, y[0], y[1])) {
			continue;
		}
		for (z = 0; z < q; z++) {
			y[2] = z;
			F->Linear_algebra->mult_matrix_matrix(
					y, T, pt, 1, 3, 3, 0 /* verbose_level */);
			if (Poly_f->evaluate_at_a_point(f, pt)
					|| Poly_g->evaluate_at_a_point(g, pt)) {
				continue;
			}
			if (nb_pts == deg_R) {
				cout << "resultant_domain::common_points "
						"too many common points" << endl;
				exit(1);
			}
			F->Projective_space_basic->PG_element_normalize(
					pt, 1, 3, 0 /* verbose_level */);
			Int_vec_copy(pt, Pts + nb_pts * 3, 3);
			Roots[nb_pts] = a;
			nb_pts++;
		}
	}
	if (f_v) {
		cout << "resultant_domain::common_points done, "
				"nb_pts=" << nb_pts << endl;
	}
}

int resultant_domain::eliminant_with_change_of_coordinates(
		homogeneous_polynomial_domain *Poly_f, int *f,
		homogeneous_polynomial_domain *Poly_g, int *g,
		int *T, int *&R, int &deg_R, int verbose_level)
// Chooses an invertible matrix T[3 * 3] and computes the eliminant of
// f(x * T) and g(x * T), where x = (x0,x1,x2) is a row vector.
// The last row of T is the center of projection. It lies on neither curve.
// If (y0,y1,y2) * T is a common point of the two curves,
// then (y0,y1) is a root of R, and all roots of R arise in this way
// (over the algebraic closure of F).
// R is the zero form if and only if the curves have a common component.
// Returns 2 if different common points over F belong to different roots.
// Returns 1 if this is not possible, or if there is a common component.
// Returns 0 if every point of PG(2,q) lies on one of the curves.
// In this case, there is no such T, and R = NULL.
{
	int f_v = (verbose_level >= 1);
	int center[3];
	int center2[3];
	int *Pts;
	int *Roots;
	int nb_pts;
	int quality = 1;

	if (f_v) {
		cout << "resultant_domain::eliminant_with_change_of_coordinates" << endl;
	}
	check_ternary_forms(Poly_f, Poly_g);

	R = NULL;
	deg_R = Poly_f->degree * Poly_g->degree;
	if (!find_center_of_projection(
			Poly_f, f, Poly_g, g,
			NULL /* Pts */, 0 /* nb_pts */,
			center, verbose_level - 1)) {
		return 0;
	}
	eliminant_from_center(
			Poly_f, f, Poly_g, g, center, T, R, deg_R, verbose_level - 1);

	if (!Int_vec_is_zero(R, deg_R + 1)) {

		// now that we know the common points, try to separate them:
		common_points(
				Poly_f, f, Poly_g, g, T, R, deg_R,
				Pts, Roots, nb_pts, verbose_level - 1);
		if (find_center_of_projection(
				Poly_f, f, Poly_g, g, Pts, nb_pts,
				center2, verbose_level - 1)) {
			quality = 2;
			if (center2[0] != center[0] || center2[1] != center[1]
					|| center2[2] != center[2]) {
				FREE_int(R);
				eliminant_from_center(
						Poly_f, f, Poly_g, g, center2, T, R, deg_R,
						verbose_level - 1);
			}
		}
		FREE_int(Pts);
		FREE_int(Roots);
	}

	if (f_v) {
		cout << "resultant_domain::eliminant_with_change_of_coordinates "
				"done, quality=" << quality << endl;
	}
	return quality;
}

void resultant_domain::check_ternary_forms(
		homogeneous_polynomial_domain *Poly_f,
		homogeneous_polynomial_domain *Poly_g)
{
	if (Poly_f->get_F() != F || Poly_g->get_F() != F) {
		cout << "resultant_domain::check_ternary_forms "
				"the forms must be defined over the field of the domain" << endl;
		exit(1);
	}
	if (Poly_f->nb_variables != 3 || Poly_g->nb_variables != 3) {
		cout << "resultant_domain::check_ternary_forms "
				"need three variables" << endl;
		exit(1);
	}
}

void resultant_domain::read_coefficients(
		std::string &label, int *&v, int &len, int verbose_level)
// Reads a vector of field elements, either from a list of numbers
// or from the label of a vector object.
// If q is prime, all integers are allowed and will be reduced modulo q.
{
	int i;

	Get_int_vector_from_label(label, v, len, verbose_level);
	for (i = 0; i < len; i++) {
		if (F->e == 1) {
			v[i] = ((v[i] % F->q) + F->q) % F->q;
		}
		else if (v[i] < 0 || v[i] >= F->q) {
			cout << "resultant_domain::read_coefficients "
					"the coefficient " << v[i] << " is not an element of the field "
					"of order " << F->q << endl;
			exit(1);
		}
	}
}

void resultant_domain::read_polynomial(
		std::string &label, int *&f, int &m, int verbose_level)
// The input lists the lowest coefficient first,
// like all other commands for polynomials in one variable.
// The output f[m + 1] lists the highest coefficient first, and f[0] != 0.
{
	int *v;
	int len, i;

	read_coefficients(label, v, len, verbose_level);
	while (len && v[len - 1] == 0) {
		len--;
	}
	if (len == 0) {
		cout << "resultant_domain::read_polynomial "
				"the polynomial must not be zero" << endl;
		exit(1);
	}
	m = len - 1;
	f = NEW_int(m + 1);
	for (i = 0; i <= m; i++) {
		f[i] = v[m - i];
	}
	FREE_int(v);
}

void resultant_domain::print_polynomial(
		std::ostream &ost, int *f, int m)
// f[m + 1], highest degree first
{
	unipoly_object A;
	int i;

	FX->create_object_of_degree(A, m);
	for (i = 0; i <= m; i++) {
		FX->s_i(A, i) = f[m - i];
	}
	FX->print_object(A, ost);
	FX->delete_object(A);
}

void resultant_domain::do_resultant(
		std::string &A_coeffs, std::string &B_coeffs,
		int verbose_level)
// used in finite_field_activity, command -resultant
{
	int f_v = (verbose_level >= 1);
	int *f, *g;
	int m, n, r;

	if (f_v) {
		cout << "resultant_domain::do_resultant" << endl;
	}
	read_polynomial(A_coeffs, f, m, 0 /* verbose_level */);
	read_polynomial(B_coeffs, g, n, 0 /* verbose_level */);
	r = resultant(f, m, g, n, verbose_level - 2);

	cout << "A(X) = ";
	print_polynomial(cout, f, m);
	cout << endl;
	cout << "B(X) = ";
	print_polynomial(cout, g, n);
	cout << endl;
	cout << "resultant of A(X) and B(X) = " << r << endl;
	if (r) {
		cout << "A(X) and B(X) have no common root "
				"(in any extension field)" << endl;
	}
	else {
		cout << "A(X) and B(X) have a common root "
				"(possibly in an extension field)" << endl;
	}

	FREE_int(f);
	FREE_int(g);
	if (f_v) {
		cout << "resultant_domain::do_resultant done" << endl;
	}
}

void resultant_domain::do_discriminant(
		std::string &A_coeffs, int verbose_level)
// used in finite_field_activity, command -discriminant
{
	int f_v = (verbose_level >= 1);
	int *f;
	int m, d;

	if (f_v) {
		cout << "resultant_domain::do_discriminant" << endl;
	}
	read_polynomial(A_coeffs, f, m, 0 /* verbose_level */);
	d = discriminant(f, m, verbose_level - 2);

	cout << "A(X) = ";
	print_polynomial(cout, f, m);
	cout << endl;
	cout << "discriminant of A(X) = " << d << endl;
	if (d) {
		cout << "A(X) has no multiple root (in any extension field)" << endl;
	}
	else {
		cout << "A(X) has a multiple root "
				"(possibly in an extension field)" << endl;
	}

	FREE_int(f);
	if (f_v) {
		cout << "resultant_domain::do_discriminant done" << endl;
	}
}

void resultant_domain::do_eliminant(
		homogeneous_polynomial_domain *Poly_f, std::string &f_coeffs,
		homogeneous_polynomial_domain *Poly_g, std::string &g_coeffs,
		int verbose_level)
// used in polynomial_ring_activity, command -eliminant
{
	int f_v = (verbose_level >= 1);
	int *f, *g;
	int *R;
	int T[9];
	int len_f, len_g, deg_R, quality;
	int a, i;

	if (f_v) {
		cout << "resultant_domain::do_eliminant" << endl;
	}
	check_ternary_forms(Poly_f, Poly_g);
	read_coefficients(f_coeffs, f, len_f, 0 /* verbose_level */);
	read_coefficients(g_coeffs, g, len_g, 0 /* verbose_level */);
	if (len_f != Poly_f->get_nb_monomials()
			|| len_g != Poly_g->get_nb_monomials()) {
		cout << "resultant_domain::do_eliminant "
				"the number of coefficients must be "
				<< Poly_f->get_nb_monomials() << " and "
				<< Poly_g->get_nb_monomials() << ", but it is "
				<< len_f << " and " << len_g << endl;
		exit(1);
	}
	if (Int_vec_is_zero(f, len_f) || Int_vec_is_zero(g, len_g)) {
		cout << "resultant_domain::do_eliminant "
				"the forms must not be zero" << endl;
		exit(1);
	}

	cout << "f = " << Poly_f->stringify_algebraic_notation(f) << endl;
	cout << "g = " << Poly_g->stringify_algebraic_notation(g) << endl;

	quality = eliminant_with_change_of_coordinates(
			Poly_f, f, Poly_g, g, T, R, deg_R, verbose_level - 2);

	if (quality == 0) {
		cout << "every point of the plane lies on one of the curves, "
				"there is no center of projection over this field" << endl;
	}
	else {
		cout << "center of projection = ";
		Int_vec_print(cout, T + 6, 3);
		cout << endl;
		if (quality == 1) {
			cout << "some line through the center contains "
					"more than one common point" << endl;
		}
		cout << "matrix T of the change of coordinates:" << endl;
		Int_matrix_print(T, 3, 3);

		// R[i] is the coefficient of x0^{deg_R - i} * x1^i:
		cout << "eliminant of degree " << deg_R << " = ";
		Int_vec_print(cout, R, deg_R + 1);
		cout << endl;
		cout << "(coefficients of x0^" << deg_R << ", x0^" << deg_R - 1
				<< "*x1, ..., x1^" << deg_R << ")" << endl;

		if (Int_vec_is_zero(R, deg_R + 1)) {
			cout << "the eliminant is zero, "
					"the curves have a common component" << endl;
		}
		else {
			int *Pts;
			int *Roots;
			int nb_pts;
			int nb_roots = 0;

			common_points(
					Poly_f, f, Poly_g, g, T, R, deg_R,
					Pts, Roots, nb_pts, verbose_level - 2);

			// the roots (x0,x1) = (1,a), and (0,1) for a = q:
			for (a = 0; a <= F->q; a++) {
				int x0 = (a < F->q) ? 1 : 0;
				int x1 = (a < F->q) ? a : 1;

				if (evaluate_binary_form(R, deg_R, x0, x1)) {
					continue;
				}
				nb_roots++;
				cout << "root (" << x0 << "," << x1 << "), common points:";
				for (i = 0; i < nb_pts; i++) {
					if (Roots[i] == a) {
						cout << " (" << Pts[i * 3] << "," << Pts[i * 3 + 1]
								<< "," << Pts[i * 3 + 2] << ")";
					}
				}
				cout << endl;
			}
			cout << "number of roots over this field = " << nb_roots << endl;
			cout << "number of common points over this field = "
					<< nb_pts << endl;
			FREE_int(Pts);
			FREE_int(Roots);
		}
		FREE_int(R);
	}

	FREE_int(f);
	FREE_int(g);
	if (f_v) {
		cout << "resultant_domain::do_eliminant done" << endl;
	}
}


}}}}
