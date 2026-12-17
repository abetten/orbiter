/*
 * pc_combinatorics.cpp
 *
 *  Created on: Feb 27, 2026
 *      Author: betten
 */



#include "layer1_foundations/foundations.h"
#include "layer2_discreta/discreta.h"
#include "layer3_group_actions/group_actions.h"
#include "classification.h"

using namespace std;

namespace orbiter {
namespace layer4_classification {
namespace poset_classification {



pc_combinatorics::pc_combinatorics()
{
	Record_birth();

	PC = NULL;


}

pc_combinatorics::~pc_combinatorics()
{
	Record_death();
}

void pc_combinatorics::init(
		poset_classification *PC,
		int verbose_level)
{
	pc_combinatorics::PC = PC;

}

void pc_combinatorics::compute_incidence_matrix_stack(
		miscellaneous::data_structures::lint_matrix **&Matrix_stack,
		int k,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "pc_combinatorics::compute_incidence_matrix_stack" << endl;
	}

	int h;

	Matrix_stack = (miscellaneous::data_structures::lint_matrix **) NEW_pvoid(k);

	for (h = 0; h < k; h++) {

		if (f_v) {
			cout << "pc_combinatorics::compute_incidence_matrix_stack "
					"level " << h << " / " << k
					<< " before Kramer_Mesner_matrix_neighboring" << endl;
		}
		Kramer_Mesner_matrix_neighboring(
				h,
				Matrix_stack[h],
				verbose_level - 2);

		if (f_v) {
			cout << "pc_combinatorics::compute_incidence_matrix_stack "
					"matrix level " << h << " computed" << endl;
		}
	}


	if (f_v) {
		cout << "pc_combinatorics::compute_incidence_matrix_stack done" << endl;
	}
}


void pc_combinatorics::compute_Kramer_Mesner_matrix(
		int t, int k,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "pc_combinatorics::compute_Kramer_Mesner_matrix" << endl;
		cout << "pc_combinatorics::compute_Kramer_Mesner_matrix verbose_level = " << verbose_level << endl;
	}


	// compute Stack of neighboring Kramer Mesner matrices

	miscellaneous::data_structures::lint_matrix **Matrix_stack;


	if (f_v) {
		cout << "pc_combinatorics::compute_Kramer_Mesner_matrix "
				"before compute_incidence_matrix_stack" << endl;
	}
	compute_incidence_matrix_stack(
			Matrix_stack,
			k,
			verbose_level);
	if (f_v) {
		cout << "pc_combinatorics::compute_Kramer_Mesner_matrix "
				"after compute_incidence_matrix_stack" << endl;
	}


#if 0
	int h;

	Matrix_stack = (miscellaneous::data_structures::lint_matrix **) NEW_pvoid(k);

	for (h = 0; h < k; h++) {

		if (f_v) {
			cout << "pc_combinatorics::compute_Kramer_Mesner_matrix "
					"level " << h << " / " << k
					<< " before Kramer_Mesner_matrix_neighboring" << endl;
		}
		Kramer_Mesner_matrix_neighboring(
				h,
				Matrix_stack[h],
				verbose_level - 2);

		if (f_v) {
			cout << "pc_combinatorics::compute_Kramer_Mesner_matrix "
					"matrix level " << h << " computed" << endl;
		}
	}
#endif

	miscellaneous::data_structures::lint_matrix *Mtk;


	if (f_v) {
		cout << "pc_combinatorics::compute_Kramer_Mesner_matrix "
				"before Mtk_from_MM" << endl;
	}
	Mtk_from_Matrix_stack(
			Matrix_stack,
			t, k,
			Mtk,
			verbose_level);
	if (f_v) {
		cout << "pc_combinatorics::compute_Kramer_Mesner_matrix "
				"after Mtk_from_MM" << endl;
		cout << "pc_combinatorics::compute_Kramer_Mesner_matrix "
				"M_{" << t << "," << k << "} "
				"has size " << Mtk->m << " x " << Mtk->n << "." << endl;

	}

	miscellaneous::data_structures::lint_matrix *Mtk_inf;


	if (f_v) {
		cout << "pc_combinatorics::compute_Kramer_Mesner_matrix "
				"before Asup_to_Ainf" << endl;
	}
	Asup_to_Ainf(
			t, k,
			Mtk, Mtk_inf, verbose_level);
	if (f_v) {
		cout << "pc_combinatorics::compute_Kramer_Mesner_matrix "
				"after Asup_to_Ainf" << endl;
	}


	miscellaneous::orbiter_kernel_system::file_io Fio;

	string fname;

	fname = PC->get_problem_label() + "_KM_" + std::to_string(t) + "_" + std::to_string(k) + ".csv";

	Mtk->write_csv(
			fname, verbose_level);


	if (f_v) {
		cout << "pc_combinatorics::compute_Kramer_Mesner_matrix Written file " << fname << " of size "
			<< Fio.file_size(fname) << endl;
	}

	fname = PC->get_problem_label() + "_KM_inf_" + std::to_string(t) + "_" + std::to_string(k) + ".csv";

	Mtk_inf->write_csv(
			fname, verbose_level);


	if (f_v) {
		cout << "pc_combinatorics::compute_Kramer_Mesner_matrix Written file " << fname << " of size "
			<< Fio.file_size(fname) << endl;
	}



	if (f_v) {
		cout << "pc_combinatorics::compute_Kramer_Mesner_matrix "
				"computing Kramer-Mesner matrices done" << endl;
	}

	int i;

	for (i = 0; i < k; i++) {
		FREE_OBJECT(Matrix_stack[i]);
	}
	FREE_pvoid((void **) Matrix_stack);
	FREE_OBJECT(Mtk);
	FREE_OBJECT(Mtk_inf);

	if (f_v) {
		cout << "pc_combinatorics::compute_Kramer_Mesner_matrix done" << endl;
	}
}


void pc_combinatorics::Plesken_matrices(
		miscellaneous::data_structures::lint_matrix **&Matrix_stack,
		int *&Pup,
		int *&Pdown,
		int &N,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "pc_combinatorics::Plesken_matrices" << endl;
	}


	int k;

	k = PC->get_depth();

	if (f_v) {
		cout << "pc_combinatorics::compute_Kramer_Mesner_matrix "
				"before compute_incidence_matrix_stack" << endl;
	}
	compute_incidence_matrix_stack(
			Matrix_stack,
			k,
			verbose_level);
	if (f_v) {
		cout << "pc_combinatorics::compute_Kramer_Mesner_matrix "
				"after compute_incidence_matrix_stack" << endl;
	}



	int N2;

	if (f_v) {
		cout << "pc_combinatorics::Plesken_matrices before Plesken_matrix_up" << endl;
	}

	Plesken_matrix_up(
			k,
			Matrix_stack,
			Pup, N, verbose_level - 2);

	if (f_v) {
		cout << "pc_combinatorics::Plesken_matrices after Plesken_matrix_up" << endl;
	}


	if (f_v) {
		cout << "pc_combinatorics::Plesken_matrices Pup = " << endl;
		Int_matrix_print(Pup, N, N);
	}

	if (f_v) {
		cout << "pc_combinatorics::Plesken_matrices before Plesken_matrix_down" << endl;
	}

	Plesken_matrix_down(
			k,
			Matrix_stack,
			Pdown, N2, verbose_level - 2);

	if (f_v) {
		cout << "pc_combinatorics::Plesken_matrices after Plesken_matrix_down" << endl;
	}

	if (N2 != N) {
		cout << "pc_combinatorics::Plesken_matrices N2 != N" << endl;
		exit(1);
	}

	if (f_v) {
		cout << "pc_combinatorics::Plesken_matrices Pdown = " << endl;
		Int_matrix_print(Pdown, N, N);
	}

	if (f_v) {
		cout << "pc_combinatorics::Plesken_matrices done" << endl;
	}
}

void pc_combinatorics::Plesken_matrix_up(
		int depth,
		miscellaneous::data_structures::lint_matrix **Matrix_stack,
		int *&P, int &N, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int *Nb;
	int *Fst;
	//int *Pij;
	int i, j;
	//int N1, N2;

	if (f_v) {
		cout << "pc_combinatorics::Plesken_matrix_up" << endl;
	}
	N = 0;
	Nb = NEW_int(depth + 1);
	Fst = NEW_int(depth + 2);
	Fst[0] = 0;
	for (i = 0; i <= depth; i++) {
		Nb[i] = PC->get_Poo()->nb_orbits_at_level(i);
		Fst[i + 1] = Fst[i] + Nb[i];
		N += Nb[i];
	}
	P = NEW_int(N * N);
	for (i = 0; i <= depth; i++) {
		for (j = 0; j <= depth; j++) {

#if 0
			Plesken_submatrix_up(
					i, j, Pij, N1, N2, verbose_level - 1);
#endif



			miscellaneous::data_structures::lint_matrix *Mij;


			if (f_v) {
				cout << "pc_combinatorics::Plesken_matrix_up "
						"before Mtk_from_Matrix_stack" << endl;
			}
			Mtk_from_Matrix_stack(
					Matrix_stack,
					i, j,
					Mij,
					verbose_level);
			if (f_v) {
				cout << "pc_combinatorics::Plesken_matrix_up "
						"after Mtk_from_MM" << endl;
				cout << "pc_combinatorics::Plesken_matrix_up "
						"M_{" << i << "," << j << "} "
						"has size " << Mij->m << " x " << Mij->n << "." << endl;

			}




			int a, b;
			long int cnt;



			for (a = 0; a < Mij->m; a++) {
				for (b = 0; b < Mij->n; b++) {
					//cnt = Pij[a * N2 + b];
					cnt = Mij->s_ij(a, b);
					P[(Fst[i] + a) * N + Fst[j] + b] = cnt;
				}
			}
			//FREE_int(Pij);
			FREE_OBJECT(Mij);
		}
	}

	FREE_int(Nb);
	FREE_int(Fst);

	if (f_v) {
		cout << "pc_combinatorics::Plesken_matrix_up done" << endl;
	}
}




void pc_combinatorics::Plesken_matrix_down(
		int depth,
		miscellaneous::data_structures::lint_matrix **Matrix_stack,
		int *&P, int &N, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "pc_combinatorics::Plesken_matrix_down" << endl;
	}

	int *Nb;
	int *Fst;
	int i, j;

	N = 0;
	Nb = NEW_int(depth + 1);
	Fst = NEW_int(depth + 2);
	Fst[0] = 0;
	for (i = 0; i <= depth; i++) {
		Nb[i] = PC->get_Poo()->nb_orbits_at_level(i);
		Fst[i + 1] = Fst[i] + Nb[i];
		N += Nb[i];
	}
	P = NEW_int(N * N);
	for (i = 0; i <= depth; i++) {
		for (j = 0; j <= depth; j++) {


			miscellaneous::data_structures::lint_matrix *Mij;


			if (f_v) {
				cout << "pc_combinatorics::Plesken_matrix_down "
						"before Mtk_from_Matrix_stack" << endl;
			}
			Mtk_from_Matrix_stack(
					Matrix_stack,
					i, j,
					Mij,
					verbose_level);
			if (f_v) {
				cout << "pc_combinatorics::Plesken_matrix_down "
						"after Mtk_from_Matrix_stack" << endl;
				cout << "pc_combinatorics::Plesken_matrix_down "
						"M_{" << i << "," << j << "} "
						"has size " << Mij->m << " x " << Mij->n << "." << endl;

			}

			miscellaneous::data_structures::lint_matrix *M_inf;

			Asup_to_Ainf(
					i, j,
					Mij,
					M_inf,
					verbose_level);


			int a, b;
			long int cnt;

			for (a = 0; a < M_inf->m; a++) {
				for (b = 0; b < M_inf->n; b++) {
					cnt = M_inf->s_ij(a, b);
					P[(Fst[i] + a) * N + Fst[j] + b] = cnt;
				}
			}

			FREE_OBJECT(Mij);
			FREE_OBJECT(M_inf);
			//FREE_int(Pij);
		}
	}

	FREE_int(Nb);
	FREE_int(Fst);

	if (f_v) {
		cout << "pc_combinatorics::Plesken_matrix_down done" << endl;
	}
}


#if 0
void pc_combinatorics::Plesken_matrix_down(
		int depth,
		miscellaneous::data_structures::lint_matrix **Matrix_stack,
		int *&P, int &N, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int *Nb;
	int *Fst;
	//int *Pij;
	int i, j;
	//int N1, N2;

	if (f_v) {
		cout << "pc_combinatorics::Plesken_matrix_down" << endl;
	}
	N = 0;
	Nb = NEW_int(depth + 1);
	Fst = NEW_int(depth + 2);
	Fst[0] = 0;
	for (i = 0; i <= depth; i++) {
		Nb[i] = PC->get_Poo()->nb_orbits_at_level(i);
		Fst[i + 1] = Fst[i] + Nb[i];
		N += Nb[i];
	}
	P = NEW_int(N * N);
	for (i = 0; i <= depth; i++) {
		for (j = 0; j <= depth; j++) {


			miscellaneous::data_structures::lint_matrix *Mij;


			if (f_v) {
				cout << "pc_combinatorics::Plesken_matrix_down "
						"before Mtk_from_MM" << endl;
			}
			Mtk_from_Matrix_stack(
					Matrix_stack,
					i, j,
					Mij,
					verbose_level);
			if (f_v) {
				cout << "pc_combinatorics::Plesken_matrix_down "
						"after Mtk_from_MM" << endl;
				cout << "pc_combinatorics::Plesken_matrix_down "
						"M_{" << i << "," << j << "} "
						"has size " << Mij->m << " x " << Mij->n << "." << endl;

			}



#if 0
			Plesken_submatrix_down(i, j,
					Pij, N1, N2, verbose_level - 1);
#endif

			for (a = 0; a < N1; a++) {
				for (b = 0; b < N2; b++) {
					cnt = Pij[a * N2 + b];
					P[(Fst[i] + a) * N + Fst[j] + b] = cnt;
				}
			}
			//FREE_int(Pij);
		}
	}
	if (f_v) {
		cout << "pc_combinatorics::Plesken_matrix_down done" << endl;
	}
}
#endif

#if 0
void pc_combinatorics::Plesken_submatrix_up(
		int i, int j,
		int *&Pij, int &N1, int &N2, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int a, b;

	if (f_v) {
		cout << "pc_combinatorics::Plesken_submatrix_up "
				"i=" << i << " j=" << j << endl;
	}
	N1 = PC->get_Poo()->nb_orbits_at_level(i);
	N2 = PC->get_Poo()->nb_orbits_at_level(j);
	Pij = NEW_int(N1 * N2);
	for (a = 0; a < N1; a++) {
		for (b = 0; b < N2; b++) {
			Pij[a * N2 + b] = count_incidences_up(
					i, a, j, b, verbose_level - 1);
		}
	}
	if (f_v) {
		cout << "pc_combinatorics::Plesken_submatrix_up done" << endl;
	}
}

void pc_combinatorics::Plesken_submatrix_down(
		int i, int j,
		int *&Pij, int &N1, int &N2, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int a, b;

	if (f_v) {
		cout << "pc_combinatorics::Plesken_submatrix_down "
				"i=" << i << " j=" << j << endl;
	}
	N1 = PC->get_Poo()->nb_orbits_at_level(i);
	N2 = PC->get_Poo()->nb_orbits_at_level(j);
	Pij = NEW_int(N1 * N2);
	for (a = 0; a < N1; a++) {
		for (b = 0; b < N2; b++) {
			Pij[a * N2 + b] = count_incidences_down(
					i, a, j, b, verbose_level - 1);
		}
	}
	if (f_v) {
		cout << "pc_combinatorics::Plesken_submatrix_down done" << endl;
	}
}

int pc_combinatorics::count_incidences_up(
		int lvl1, int po1,
		int lvl2, int po2, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int f_vv = (verbose_level >= 2);
	long int *set;
	long int *set1;
	long int *set2;
	int ol, i, cnt = 0;
	int f_contained;

	if (f_v) {
		cout << "pc_combinatorics::count_incidences_up "
				"lvl1=" << lvl1 << " po1=" << po1
				<< " lvl2=" << lvl2 << " po2=" << po2 << endl;
	}
	if (lvl1 > lvl2) {
		return 0;
	}
	set = NEW_lint(lvl2 + 1);
	set1 = NEW_lint(lvl2 + 1);
	set2 = NEW_lint(lvl2 + 1);

	PC->get_Poo()->orbit_element_unrank(
			lvl1, po1, 0 /*el1 */,
			set1, 0 /* verbose_level */);

	ol = PC->get_Poo()->orbit_length_as_int(po2, lvl2);

	if (f_vv) {
		cout << "set1=";
		Lint_vec_print(cout, set1, lvl1);
		cout << endl;
	}

	for (i = 0; i < ol; i++) {

		Lint_vec_copy(set1, set, lvl1);


		PC->get_Poo()->orbit_element_unrank(
				lvl2, po2, i, set2, 0 /* verbose_level */);

		if (f_vv) {
			cout << "set2 " << i << " / " << ol << "=";
			Lint_vec_print(cout, set2, lvl2);
			cout << endl;
		}

		f_contained = PC->get_poset()->is_contained(
				set, lvl1, set2, lvl2, verbose_level - 2);

		if (f_vv) {
			cout << "f_contained=" << f_contained << endl;
		}


		if (f_contained) {
			cnt++;
		}
	}


	FREE_lint(set);
	FREE_lint(set1);
	FREE_lint(set2);
	if (f_v) {
		cout << "pc_combinatorics::count_incidences_up "
				"lvl1=" << lvl1 << " po1=" << po1
				<< " lvl2=" << lvl2 << " po2=" << po2
				<< " cnt=" << cnt << endl;
	}
	return cnt;
}


int pc_combinatorics::count_incidences_down(
		int lvl1, int po1, int lvl2, int po2, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int f_vv = (verbose_level >= 2);
	long int *set;
	long int *set1;
	long int *set2;
	int ol, i, cnt = 0;
	int f_contained;

	if (f_v) {
		cout << "pc_combinatorics::count_incidences_down "
				"lvl1=" << lvl1 << " po1=" << po1
				<< " lvl2=" << lvl2 << " po2=" << po2 << endl;
	}
	if (lvl1 > lvl2) {
		return 0;
	}
	set = NEW_lint(lvl2 + 1);
	set1 = NEW_lint(lvl2 + 1);
	set2 = NEW_lint(lvl2 + 1);

	PC->get_Poo()->orbit_element_unrank(
			lvl2, po2, 0 /*el1 */, set2,
			0 /* verbose_level */);

	ol = PC->get_Poo()->orbit_length_as_int(po1, lvl1);

	if (f_vv) {
		cout << "set2=";
		Lint_vec_print(cout, set2, lvl2);
		cout << endl;
	}

	for (i = 0; i < ol; i++) {

		Lint_vec_copy(set2, set, lvl2);


		PC->get_Poo()->orbit_element_unrank(
				lvl1, po1, i, set1,
				0 /* verbose_level */);

		if (f_vv) {
			cout << "set1 " << i << " / " << ol << "=";
			Lint_vec_print(cout, set1, lvl1);
			cout << endl;
		}


		f_contained = PC->get_poset()->is_contained(
				set1, lvl1, set, lvl2, verbose_level - 2);

		if (f_vv) {
			cout << "f_contained=" << f_contained << endl;
		}

		if (f_contained) {
			cnt++;
		}
	}


	FREE_lint(set);
	FREE_lint(set1);
	FREE_lint(set2);
	if (f_v) {
		cout << "pc_combinatorics::count_incidences_down "
				"lvl1=" << lvl1 << " po1=" << po1
				<< " lvl2=" << lvl2 << " po2=" << po2
				<< " cnt=" << cnt << endl;
	}
	return cnt;
}
#endif

void pc_combinatorics::Asup_to_Ainf(
		int t, int k,
		miscellaneous::data_structures::lint_matrix *M_sup,
		miscellaneous::data_structures::lint_matrix *&M_inf,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	algebra::ring_theory::longinteger_domain D;
	algebra::ring_theory::longinteger_object quo, rem, aa, bb, cc;
	algebra::ring_theory::longinteger_object go;
	algebra::ring_theory::longinteger_object *go_t;
	algebra::ring_theory::longinteger_object *go_k;
	algebra::ring_theory::longinteger_object *ol_t;
	algebra::ring_theory::longinteger_object *ol_k;
	int Nt, Nk;
	int i, j;
	long int a, c;

	if (f_v) {
		cout << "pc_combinatorics::Asup_to_Ainf" << endl;
	}
	Nt = PC->get_Poo()->nb_orbits_at_level(t);
	Nk = PC->get_Poo()->nb_orbits_at_level(k);
	PC->get_Poo()->get_stabilizer_order(0, 0, go);


	M_inf = NEW_OBJECT(miscellaneous::data_structures::lint_matrix);

	M_inf->allocate_and_initialize_with_zero(
			Nt, Nk);

	if (f_v) {
		cout << "pc_combinatorics::Asup_to_Ainf go=" << go << endl;
	}
	go_t = NEW_OBJECTS(algebra::ring_theory::longinteger_object, Nt);
	go_k = NEW_OBJECTS(algebra::ring_theory::longinteger_object, Nk);
	ol_t = NEW_OBJECTS(algebra::ring_theory::longinteger_object, Nt);
	ol_k = NEW_OBJECTS(algebra::ring_theory::longinteger_object, Nk);
	if (f_v) {
		cout << "pc_combinatorics::Asup_to_Ainf "
				"computing orbit lengths t-orbits" << endl;
	}
	for (i = 0; i < Nt; i++) {
		PC->get_Poo()->get_stabilizer_order(t, i, go_t[i]);
		D.integral_division_exact(go, go_t[i], ol_t[i]);
	}
	if (f_v) {
		cout << "i : go_t[i] : ol_t[i]" << endl;
		for (i = 0; i < Nt; i++) {
			cout << i << " : " << go_t[i] << " : " << ol_t[i] << endl;
		}
	}
	if (f_v) {
		cout << "pc_combinatorics::Asup_to_Ainf "
				"computing orbit lengths k-orbits" << endl;
	}
	for (i = 0; i < Nk; i++) {
		PC->get_Poo()->get_stabilizer_order(k, i, go_k[i]);
		D.integral_division_exact(go, go_k[i], ol_k[i]);
	}
	if (f_v) {
		cout << "i : go_k[i] : ol_k[i]" << endl;
		for (i = 0; i < Nk; i++) {
			cout << i << " : " << go_k[i] << " : " << ol_k[i] << endl;
		}
	}
	if (f_v) {
		cout << "pc_combinatorics::Asup_to_Ainf "
				"computing Ainf" << endl;
	}
	for (i = 0; i < Nt; i++) {
		for (j = 0; j < Nk; j++) {
			a = M_sup->s_ij(i, j);
			aa.create(a);
			D.mult(ol_t[i], aa, bb);
			D.integral_division(bb, ol_k[j], cc, rem, 0);
			if (!rem.is_zero()) {
				cout << "pc_combinatorics::Asup_to_Ainf "
						"stabilizer order does not "
						"divide group order" << endl;
				cout << "i=" << i << " j=" << j
						<< " M_sup[i,j] = " << a
						<< " ol_t[i]=" << ol_t[i]
						<< " ol_k[j]=" << ol_k[j] << endl;
				exit(1);
			}
			c = cc.as_lint();
			M_inf->s_ij(i, j) = c;
		}
	}
	if (f_v) {
		cout << "pc_combinatorics::Asup_to_Ainf "
				"computing Ainf done" << endl;
	}
	FREE_OBJECTS(go_t);
	FREE_OBJECTS(go_k);
	FREE_OBJECTS(ol_t);
	FREE_OBJECTS(ol_k);
	if (f_v) {
		cout << "pc_combinatorics::Asup_to_Ainf done" << endl;
	}
}

void pc_combinatorics::test_for_multi_edge_in_classification_graph(
		int depth, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i, f, l, j, h1;

	if (f_v) {
		cout << "pc_combinatorics::test_for_multi_edge_in_classification_graph "
				"depth=" << depth << endl;
	}
	for (i = 0; i <= depth; i++) {
		f = PC->get_Poo()->first_node_at_level(i);
		l = PC->get_Poo()->nb_orbits_at_level(i);
		if (f_v) {
			cout << "pc_combinatorics::test_for_multi_edge_in_classification_graph "
					"level=" << i << " with " << l << " nodes" << endl;
		}
		for (j = 0; j < l; j++) {
			poset_orbit_node *O;

			//O = &root[f + j];
			O = PC->get_Poo()->get_node_ij(i, j);
			for (h1 = 0; h1 < O->get_nb_of_extensions(); h1++) {
				extension *E1 = O->get_E(h1); // O->E + h1;

				if (E1->get_type() != EXTENSION_TYPE_FUSION) {
					continue;
				}

				//cout << "fusion (" << f + j << "/" << h1 << ") ->
				// (" << E1->data1 << "/" << E1->data2 << ")" << endl;
				if (E1->get_data1() == f + j) {
					cout << "multi_edge detected ! level "
							<< i << " with " << l << " nodes, "
							"fusion (" << j << "/" << h1 << ") -> "
							"(" << E1->get_data1() - f << "/"
							<< E1->get_data2() << ")" << endl;
				}

#if 0
				for (h2 = 0; h2 < O->get_nb_of_extensions(); h2++) {
					extension *E2 = O->E + h2;

					if (E2->get_type() != EXTENSION_TYPE_FUSION) {
						continue;

					if (E2->data1 == E1->data1 && E2->data2 == E1->data2) {
						cout << "multiedge detected!" << endl;
						cout << "fusion (" << f + j << "/" << h1
								<< ") -> (" << E1->get_data1() << "/"
								<< E1->get_data2() << ")" << endl;
						cout << "fusion (" << f + j << "/" << h2
								<< ") -> (" << E2->get_data1() << "/"
								<< E2->get_data2() << ")" << endl;
					}
				}
#endif

			}
		}
		if (f_v) {
			cout << "pc_combinatorics::test_for_multi_edge_in_classification_graph "
					"level=" << i << " with " << l << " nodes done" << endl;
		}
	}
	if (f_v) {
		cout << "pc_combinatorics::test_for_multi_edge_in_classification_graph "
				"done" << endl;
	}
}


void pc_combinatorics::Kramer_Mesner_matrix_neighboring(
		int level,
		miscellaneous::data_structures::lint_matrix *&M,
		int verbose_level)
// we assume that we don't use implicit fusion nodes
{
	int f_v = (verbose_level >= 1);
	int f_vv = (verbose_level >= 2);
	int f1, f2, i, j, k, I, J, len;
	poset_orbit_node *O;

	if (f_v) {
		cout << "pc_combinatorics::Kramer_Mesner_matrix_neighboring "
				"level=" << level << endl;
	}

	f1 = PC->first_node_at_level(level);
	f2 = PC->first_node_at_level(level + 1);
	if (f_v) {
		cout << "pc_combinatorics::Kramer_Mesner_matrix_neighboring "
				"f1=" << f1 << endl;
		cout << "pc_combinatorics::Kramer_Mesner_matrix_neighboring "
				"f2=" << f2 << endl;
	}

	int nb_rows, nb_cols;

	nb_rows = PC->get_Poo()->nb_orbits_at_level(level);
	if (f_v) {
		cout << "pc_combinatorics::Kramer_Mesner_matrix_neighboring "
				"nb_rows=" << nb_rows << endl;
	}
	if (nb_rows < 0) {
		cout << "pc_combinatorics::Kramer_Mesner_matrix_neighboring nb_rows < 0" << endl;
		exit(1);
	}
	nb_cols = PC->get_Poo()->nb_orbits_at_level(level + 1);
	if (f_v) {
		cout << "pc_combinatorics::Kramer_Mesner_matrix_neighboring "
				"nb_cols=" << nb_cols << endl;
	}
	if (nb_cols < 0) {
		cout << "pc_combinatorics::Kramer_Mesner_matrix_neighboring nb_cols < 0" << endl;
		exit(1);
	}

	M = NEW_OBJECT(miscellaneous::data_structures::lint_matrix);


	//M = NEW_lint(nb_rows * nb_cols);
	M->allocate_and_initialize_with_zero(
			nb_rows, nb_cols);

	//Lint_vec_zero(M, nb_rows * nb_cols);
#if 0
	for (i = 0; i < nb_rows * nb_cols; i++) {
		M[i] = 0;
	}
#endif


	if (f_v) {
		cout << "pc_combinatorics::Kramer_Mesner_matrix_neighboring "
				"the size of the matrix is " << nb_rows << " x " << nb_cols << endl;
	}

	for (i = 0; i < nb_rows; i++) {
		if (f_vv) {
			cout << "pc_combinatorics::Kramer_Mesner_matrix_neighboring "
					"row i=" << i << " / " << nb_rows << endl;
		}
		I = f1 + i;
		O = PC->get_node(I);
		for (k = 0; k < O->get_nb_of_extensions(); k++) {
			if (f_vv) {
				cout << "pc_combinatorics::Kramer_Mesner_matrix_neighboring "
						"row i=" << i << " / " << nb_rows << " extension "
						<< k << " / " << O->get_nb_of_extensions() << endl;
			}
			if (O->get_E(k)->get_type() == EXTENSION_TYPE_EXTENSION) {
				if (f_vv) {
					cout << "pc_combinatorics::Kramer_Mesner_matrix_neighboring "
							"row i=" << i << " / " << nb_rows << " extension "
							<< k << " / " << O->get_nb_of_extensions()
							<< " type extension node" << endl;
				}
				len = O->get_E(k)->get_orbit_len();
				J = O->get_E(k)->get_data();
				j = J - f2;
				M->s_ij(i, j) += len;
			}
			if (O->get_E(k)->get_type() == EXTENSION_TYPE_FUSION) {
				if (f_vv) {
					cout << "pc_combinatorics::Kramer_Mesner_matrix_neighboring "
							"row i=" << i << " / " << nb_rows << " extension "
							<< k << " / " << O->get_nb_of_extensions()
							<< " type fusion" << endl;
				}
				// fusion node
				len = O->get_E(k)->get_orbit_len();

				int I1, ext1;
				poset_orbit_node *O1;

				I1 = O->get_E(k)->get_data1();
				ext1 = O->get_E(k)->get_data2();
				O1 = PC->get_node(I1);
				if (O1->get_E(ext1)->get_type() != EXTENSION_TYPE_EXTENSION) {
					cout << "pc_combinatorics::Kramer_Mesner_matrix_neighboring "
							"O1->get_E(ext1)->type != EXTENSION_TYPE_EXTENSION "
							"something is wrong" << endl;
					exit(1);
				}
				J = O1->get_E(ext1)->get_data();

#if 0
				O->store_set(gen, level - 1);
					// stores a set of size level to gen->S
				gen->S[level] = O->E[k].pt;

				for (ii = 0; ii < level + 1; ii++) {
					gen->set[level + 1][ii] = gen->S[ii];
				}

				gen->A->element_one(gen->transporter->ith(level + 1), 0);

				J = O->apply_isomorphism(gen,
					level, I /* current_node */,
					//0 /* my_node */, 0 /* my_extension */, 0 /* my_coset */,
					k /* current_extension */, level + 1,
					false /* f_tolerant */,
					0/*verbose_level - 2*/);
				if (false) {
					cout << "after apply_isomorphism J=" << J << endl;
				}
#else

#endif




#if 0
				//cout << "fusion node:" << endl;
				//int_vec_print(cout, gen->S, level + 1);
				//cout << endl;
				gen->A->element_retrieve(O->E[k].data, gen->Elt1, 0);

				gen->A2->map_a_set(gen->S, gen->S0, level + 1, gen->Elt1, 0);
				//int_vec_print(cout, gen->S0, level + 1);
				//cout << endl;

				int_vec_heapsort(gen->S0, level + 1); //int_vec_sort(level + 1, gen->S0);

				//int_vec_print(cout, gen->S0, level + 1);
				//cout << endl;

				J = gen->find_poset_orbit_node_for_set(level + 1, gen->S0, 0);
#endif
				j = J - f2;
				M->s_ij(i, j) += len;
			}
		}
	}
	if (f_v) {
		cout << "pc_combinatorics::Kramer_Mesner_matrix_neighboring "
				"level=" << level << " done" << endl;
	}
}

void pc_combinatorics::Mtk_via_Mtr_Mrk(
		int t, int r, int k,
		long int *Mtr, long int *Mrk, long int *&Mtk,
		int nb_r1, int nb_c1, int nb_r2, int nb_c2,
		int &nb_r3, int &nb_c3,
		int verbose_level)
// Computes $M_{tk}$ via a recursion formula:
// $M_{tk} = {{k - t} \choose {k - r}} \cdot M_{t,r} \cdot M_{r,k}$.
{
	int f_v = (verbose_level >= 1);
	int i, j, h;
	long int a, b, c, s = 0;
	combinatorics::other_combinatorics::combinatorics_domain C;

	if (f_v) {
		cout << "pc_combinatorics::Mtk_via_Mtr_Mrk "
				"t = " << t << ", r = "
				<< r << ", k = " << k << endl;
	}
	if (nb_c1 != nb_r2) {
		cout << "pc_combinatorics::Mtk_via_Mtr_Mrk "
				"nb_c1 != nb_r2" << endl;
		exit(1);
	}

	nb_r3 = nb_r1;
	nb_c3 = nb_c2;
	Mtk = NEW_lint(nb_r3 * nb_c3);
	for (i = 0; i < nb_r3; i++) {
		for (j = 0; j < nb_c3; j++) {
			c = 0;
			for (h = 0; h < nb_c1; h++) {
				a = Mtr[i * nb_c1 + h];
				b = Mrk[h * nb_c2 + j];
				c += a * b;
			}
			Mtk[i * nb_c3 + j] = c;
		}
	}


	//Mtk.mult(Mtr, Mrk);

	// Mtk := {(k - t) \atop (k - r)} * M_t,k


	algebra::ring_theory::longinteger_object S;

	if (PC->get_poset()->f_subset_lattice) {
		C.binomial(
				S, k - t, k - r,
				0/* verbose_level*/);
		s = S.as_lint();
	}
	else if (PC->get_poset()->f_subspace_lattice) {
		C.q_binomial(
				S, k - t, r - t, PC->get_poset()->VS->F->q,
				0/* verbose_level*/);
		s = S.as_lint();
	}
	else {
		cout << "pc_combinatorics::Mtk_via_Mtr_Mrk "
				"unknown type of lattice" << endl;
		exit(1);
	}
	if (f_v) {
		cout << "pc_combinatorics::Mtk_via_Mtr_Mrk "
				"dividing by " << s << endl;
	}


	for (i = 0; i < nb_r3; i++) {
		for (j = 0; j < nb_c3; j++) {
			Mtk[i * nb_c3 + j] /= s;
		}
	}
	if (f_v) {
		cout << "pc_combinatorics::Mtk_via_Mtr_Mrk matrix "
				"M_{" << t << "," << k << "} "
						"of size " << nb_r3 << " x " << nb_c3
						<< " has been computed" << endl;
		}
}


void pc_combinatorics::Mtk_from_Matrix_stack(
		miscellaneous::data_structures::lint_matrix **Matrix_stack,
	int t, int k,
	miscellaneous::data_structures::lint_matrix *&Mtk,
	int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i, j;

	if (f_v) {
		cout << "pc_combinatorics::Mtk_from_Matrix_stack "
				"t = " << t << ", k = " << k << endl;
	}

	long int *T;
	int Tr, Tc;

	if (k == t) {
		//cout << "pc_combinatorics::Mtk_from_Matrix_stack "
		//		"k == t" << endl;
		//exit(1);

		int c;

		Tr = PC->get_Poo()->nb_orbits_at_level(t);
		Tc = Tr;
		T = NEW_lint(Tr * Tr);

		// make the identity matrix:

		for (i = 0; i < Tr; i++) {
			for (j = 0; j < Tc; j++) {
				if (i == j) {
					c = 1;
				}
				else {
					c = 0;
				}
				T[i * Tc + j] = c;
			}
		}

	}
	else if (k < t) {

		// make the zero matrix:

		Tr = PC->get_Poo()->nb_orbits_at_level(t);
		Tc = PC->get_Poo()->nb_orbits_at_level(k);
		T = NEW_lint(Tr * Tc);
		Lint_vec_zero(T, Tr * Tc);

	}
	else {

		long int *T2;
		int T2r, T2c;

		Tr = Matrix_stack[t]->m;
		Tc = Matrix_stack[t]->n;

		T = NEW_lint(Tr * Tc);
		for (i = 0; i < Tr; i++) {
			for (j = 0; j < Tc; j++) {
				T[i * Tc + j] = Matrix_stack[t]->s_ij(i, j);
			}
		}
		if (f_v) {
			cout << "pc_combinatorics::Mtk_from_Matrix_stack "
					"Tr=" << Tr << " Tc=" << Tc << endl;
		}

		if (t + 1 < k) {
			for (i = t + 2; i <= k; i++) {

				if (f_v) {
					cout << "pc_combinatorics::Mtk_from_Matrix_stack "
							"i = " << i << " calling Mtk_via_Mtr_Mrk" << endl;
				}

				Mtk_via_Mtr_Mrk(
					t, i - 1, i,
					T, Matrix_stack[i - 1]->Data, T2,
					Tr, Tc,
					Matrix_stack[i - 1]->m,
					Matrix_stack[i - 1]->n,
					T2r, T2c,
					verbose_level - 1);

				FREE_lint(T);
				T = T2;
				Tr = T2r;
				Tc = T2c;
				T2 = NULL;
			}
		}
		else {
		}
	}

	Mtk = NEW_OBJECT(miscellaneous::data_structures::lint_matrix);

	Mtk->allocate_and_init(Tr, Tc, T);

	FREE_lint(T);

	if (f_v) {
		cout << "pc_combinatorics::Mtk_from_Matrix_stack "
				"nb_r=" << Mtk->m << " nb_c=" << Mtk->n << endl;
	}

	if (f_v) {
		cout << "pc_combinatorics::Mtk_from_Matrix_stack "
				"t = " << t << ", k = " << k << " done" << endl;
	}
}

void pc_combinatorics::pairwise_join_and_identify(
		int lvl, int po, int *&M, int &ol,
		int f_do_element_idx, long int *&Element_idx,
		int verbose_level)
// for poset_classification_activity f_pair_relations_within_orbit
// this is for the subspace setting
{
	int f_v = (verbose_level >= 1);
	int f_vv = (verbose_level >= 2);

	if (f_v) {
		cout << "pc_combinatorics::pairwise_join_and_identify "
				"lvl=" << lvl << " po=" << po << endl;
	}

	if (!PC->get_poset()->f_subspace_lattice) {
		cout << "pc_combinatorics::pairwise_join_and_identify "
				"we must be in the subspace setting" << endl;
		exit(1);
	}


	long int *set3;
	long int *set4;
	long int *set5;
	int *Elt_transporter;
	int *basis;

	//set1 = NEW_lint(lvl);
	//set2 = NEW_lint(lvl);
	set3 = NEW_lint(2 * lvl);
	set4 = NEW_lint(2 * lvl);
	set5 = NEW_lint(2 * lvl);
	Elt_transporter = NEW_int(PC->get_poset()->A->elt_size_in_int);
	basis = NEW_int(2 * lvl * PC->get_poset()->VS->dimension);


	long int *set1;
	long int *set2;
	int i, j;
	int orbit_idx;
	int po1;

	ol = PC->get_Poo()->orbit_length_as_int(po, lvl);

	if (f_v) {
		cout << "pc_combinatorics::pairwise_join_and_identify "
				"orbit length = " << ol << endl;
	}

	M = NEW_int(ol * ol);

	Int_vec_zero(M, ol * ol);


	if (f_do_element_idx) {

		Element_idx = NEW_lint(ol * ol);
		Lint_vec_mone(Element_idx, ol * ol);
	}

	miscellaneous::data_structures::lint_matrix *Elements;

	if (f_v) {
		cout << "pc_combinatorics::pairwise_join_and_identify "
				"before get_all_orbit_elements" << endl;
	}
	Elements = PC->get_Poo()->get_all_orbit_elements(
			lvl, po,
			verbose_level);
	if (f_v) {
		cout << "pc_combinatorics::pairwise_join_and_identify "
				"after get_all_orbit_elements" << endl;
	}


	for (i = 0; i < ol; i++) {

#if 0
		PC->get_Poo()->orbit_element_unrank(
				lvl, po, i /*el1 */, set1,
				0 /* verbose_level */);
#endif

		set1 = Elements->Data + i * lvl;

		if (f_vv) {
			cout << "set1 " << i << " / " << ol << "=";
			Lint_vec_print(cout, set1, lvl);
			cout << endl;
		}

		for (j = i + 1; j < ol; j++) {

#if 0
			PC->get_Poo()->orbit_element_unrank(
					lvl, po, j, set2,
					0 /* verbose_level */);
#endif

			set2 = Elements->Data + j * lvl;

			if (f_vv) {
				cout << "set2 " << j << " / " << ol << "=";
				Lint_vec_print(cout, set2, lvl);
				cout << endl;
			}

			Lint_vec_copy(set1, set3, lvl);
			Lint_vec_copy(set2, set3 + lvl, lvl);


			int rk;

			if (f_vv) {
				cout << "pc_combinatorics::pairwise_join_and_identify for set ";
				Lint_vec_print(cout, set3, 2 * lvl);
				cout << endl;
			}

			PC->get_poset()->unrank_basis(basis, set3, 2 * lvl);

			rk = PC->get_poset()->VS->RREF_and_rank(basis, 2 * lvl);

			PC->get_poset()->rank_basis(basis, set4, rk);

			if (f_vv) {
				cout << "pc_combinatorics::pairwise_join_and_identify "
						"rk = " << rk << endl;
			}


			long int element_rank = -1;

			if (f_do_element_idx) {



				if (f_vv) {
					cout << "pc_combinatorics::pairwise_join_and_identify "
							"before orbit_element_rank" << endl;
				}
				PC->get_Poo()->orbit_element_rank(
					rk,
					po1, element_rank, set4,
					verbose_level - 2);
				if (f_vv) {
					cout << "pc_combinatorics::pairwise_join_and_identify "
							"after orbit_element_rank" << endl;
				}

				Element_idx[i * ol + j] = element_rank;
				Element_idx[j * ol + i] = element_rank;

			}
			else {

				if (f_vv) {
					cout << "pc_combinatorics::pairwise_join_and_identify "
							"before trace_set" << endl;
				}
				po1 = PC->trace_set(
						set4,
						rk, rk,
						set5, Elt_transporter,
						verbose_level - 2);
				if (f_vv) {
					cout << "pc_combinatorics::pairwise_join_and_identify "
							"after trace_set" << endl;
				}


			}

			if (f_vv) {
				cout << "pc_combinatorics::pairwise_join_and_identify "
						"po1 = " << po1 << endl;
			}

			orbit_idx = PC->get_Poo()->first_node_at_level(rk) + po1;

			if (f_vv) {
				cout << "pc_combinatorics::pairwise_join_and_identify "
						"po1 = " << po1 << " orbit_idx = " << orbit_idx << endl;
			}
			if (f_do_element_idx) {
				cout << "pc_combinatorics::pairwise_join_and_identify "
						"element_rank = " << element_rank << endl;

			}

			M[i * ol + j] = orbit_idx;
			M[j * ol + i] = orbit_idx;
		}
	}


	//FREE_lint(set1);
	//FREE_lint(set2);
	FREE_lint(set3);
	FREE_lint(set4);
	FREE_lint(set5);
	FREE_int(Elt_transporter);
	FREE_int(basis);
	FREE_OBJECT(Elements);

	if (f_v) {
		cout << "pc_combinatorics::pairwise_join_and_identify "
				"lvl=" << lvl << " po=" << po << " done" << endl;
	}
}


}}}



