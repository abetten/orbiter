/*
 * sims_io.cpp
 *
 *  Created on: Aug 24, 2019
 *      Author: betten
 */




#include "layer1_foundations/foundations.h"
#include "layer2_discreta/discreta.h"
#include "group_actions.h"


using namespace std;


namespace orbiter {
namespace layer3_group_actions {
namespace groups {


void sims::create_group_tree(
		std::string &fname,
		int f_full, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "sims::create_group_tree" << endl;
	}
	long int i, j, h, go, l;
	algebra::ring_theory::longinteger_object Go;
	int *Elt;
	int *Elt2;
	int *Fst;
	miscellaneous::orbiter_kernel_system::file_io Fio;

	Elt = NEW_int(A->elt_size_in_int);
	Elt2 = NEW_int(A->elt_size_in_int);
	group_order(Go);
	go = Go.as_lint();
	//cout << "Group of order " << go << endl;

	{
		ofstream fp(fname);

		l = last_moved_base_point() + 1;
		Fst = NEW_int(l);
		for (i = 0; i < l; i++) {
			if (i == 0) {
				Fst[i] = 0;
			}
			else {
				Fst[i] = Fst[i - 1] + orbit_len[i - 1];
			}
		}
		if (f_full) {
			for (h = 0; h < go; h++) {
				element_unrank_lint(h, Elt);
				//cout << "Element " << h << " / " << go << " : path=";
				//int_vec_print(cout, S->path, S->A->base_len);
				//cout << endl;
				fp << l;
				for (i = 0; i < l; i++) {
					j = path[i];
					fp << " " << Fst[i] + j;
					coset_rep(Elt2, i, j, 0 /* verbose_level*/);
					if (i) {
						//cout << "*" << endl;
					}
					//A->element_print_quick(Elt2, cout);
				}
				fp << endl;
				//cout << "=" << endl;
				//A->element_print_quick(Elt, cout);
				//A->element_print_as_permutation(Elt, cout);
				//cout << endl;
			}
		}
		else {
			for (h = l - 1; h >= 0; h--) {
				for (j = 0; j < orbit_len[h]; j++) {
					if (h < l - 1 && j == 0) {
						continue;
					}
					Int_vec_zero(path, l);
					path[h] = j;
					fp << h + 1;
					for (i = 0; i <= h; i++) {
						j = path[i];
						fp << " " << orbit[i][j];
					}
					fp << endl;
				}
			}
		}
		fp << "-1" << endl;
	}
	if (f_v) {
		cout << "Written file " << fname << " of size "
			<< Fio.file_size(fname) << endl;
	}
	FREE_int(Elt);
	FREE_int(Elt2);
	FREE_int(Fst);
	if (f_v) {
		cout << "sims::create_group_tree done" << endl;
	}
}

void sims::print_transversals()
{
	int i, j, l;
	cout << "sims data structure, a group of order ";
	print_group_order(cout);
	cout << endl;
	l = last_moved_base_point();
	for (i = 0 ; i <= l; i++) {
		for (j = 0; j < orbit_len[i]; j++) {
			cout << orbit[i][j] << " ";
		}
		cout << "(length " << orbit_len[i] << ")" << endl;
#if 0
		cout << "printing orbit_inv:" << endl;
		for (j = 0; j < A->degree; j++) {
			cout << orbit_inv[i][j] << " ";
		}
#endif
		cout << endl;
	}
}

void sims::print_transversals_short()
{
	int i, j, l;

	if (my_base_len != A->base_len()) {
		cout << "sims::print_transversals_short: "
				"my_base_len != A->base_len" << endl;
		exit(1);
	}
	l = last_moved_base_point();
	for (i = 0 ; i <= l; i++) {
		cout << "(";
		for (j = 0; j < orbit_len[i]; j++) {
			cout << orbit[i][j];
			if (j < orbit_len[i] - 1) {
				cout << ",";
			}
		}
		cout << ")";
		if (i < l) {
			cout << ", ";
		}
	}
	cout << endl;
}

void sims::print_transversal_lengths()
{
	Int_vec_print(cout, orbit_len, A->base_len());
	cout << endl;
#if 0
	int i, l;

	l = last_moved_base_point();
	for (i = 0 ; i <= l; i++) {
		cout << i << " base point " << orbit[i][0]
			<< " length " << orbit_len[i] << endl;
	}
#endif
}

void sims::print_orbit_len()
{
	int i;

	for (i = 0; i < A->base_len(); i++) {
		cout << orbit_len[i] << " ";
	}
	cout << endl;
}



void sims::print(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int f_vv = (verbose_level >= 2);
	int f_vvv = (verbose_level >= 3);
	int i, j;

	j = last_moved_base_point();
	cout << "sims data structure, a group of order ";
	print_group_order(cout);
	cout << endl;
	cout << "number of generators = " << nb_gen[0] << endl;
	cout << "last moved base point = " << j << endl;
	if (f_v) {
		cout << "depth : base pt : transversal "
				"length : # generators" << endl;
		for (i = 0; i <= j; i++) {
			cout << i << " : " << A->base_i(i) << " : "
					<< orbit_len[i] << " : "
					<< nb_gen[i] - nb_gen[i + 1] << endl;
		}
		cout << endl;
	}
	if (f_vv) {
		print_generator_depth_and_perm();
	}
	if (f_vvv) {
		print_generators();
		print_basic_orbits();
	}
}

void sims::print_generators()
{
	int i, j, nbg, nbg1, gen_idx;

	cout << "generators are:" << endl;
	//gens.print(cout);

	for (i = A->base_len() - 1; i >= 0; i--) {
		nbg = nb_gen[i];
		nbg1 = nb_gen[i + 1];
		cout << "level " << i << ":" << endl;
		//cout << "i=" << i << " nbg1=" << nbg1
		//<< " nbg=" << nbg << endl;
		for (j = nbg1; j < nbg; j++) {
			gen_idx = gen_perm[j];

			cout << "generator " << gen_idx << ":" << endl;
			A->Group_element->element_print(gens.ith(gen_idx), cout);
			cout << endl;
		}
		cout << "orbit_len[" << i << "]=" << orbit_len[i] << endl;
	}
	cout << endl;
}

void sims::print_generators_tex(
		std::ostream &ost)
{
	int i, j, nbg, nbg1, gen_idx; //, cnt, f_first;

	ost << "basic orbits: ";
	for (i = 0; i < A->base_len(); i++) {
		ost << orbit_len[i];
		if (i < A->base_len() - 1) {
			ost << ", ";
		}
	}
	ost << "\\\\" << endl;
	//ost << "\\begin{align*}" << endl;
	//cnt = 0;
	//f_first = true;
	for (i = A->base_len() - 1; i >= 0; i--) {
		nbg = nb_gen[i];
		nbg1 = nb_gen[i + 1];
		//cout << "i=" << i << " nbg1=" << nbg1
		//<< " nbg=" << nbg << endl;

		ost << "Level " << i << "\\\\" << endl;
		for (j = nbg1; j < nbg; j++) {
			gen_idx = gen_perm[j];

#if 0
			if ((cnt % 3) == 0) {
				if (!f_first) {
					ost << "\\\\" << endl;
				}
				ost << "&" << endl;
			}
#endif

			ost << "$$" << endl;
			ost << "g_{" << j << "}=" << endl;
			ost << "h_{" << gen_idx << "}=" << endl;
			A->Group_element->element_print_latex(gens.ith(gen_idx), ost);
			ost << "$$" << endl;

#if 0
			cnt++;
			f_first = false;
			if (j < nbg - 1) {
				ost << ", \\; " << endl;
			}
#endif
		}
	}
	//ost << "\\end{align*}" << endl;
}


void sims::print_generators_as_permutations()
{
	int i, l;

	cout << "generators as permutations:" << endl;
	l = gens.len;
	for (i = 0; i < l; i++) {
		cout << i << " : ";
		A->Group_element->element_print_as_permutation(gens.ith(i), cout);
		cout << endl;
	}
	cout << endl;
}

void sims::print_generators_as_permutations_override_action(
		actions::action *A)
{
	int i, l;

	cout << "generators as permutations (override action):" << endl;
	l = gens.len;
	for (i = 0; i < l; i++) {
		cout << i << " : ";
		A->Group_element->element_print_as_permutation(gens.ith(i), cout);
		cout << endl;
	}
	cout << endl;
}

void sims::print_basic_orbits()
{
	int i;

	if (my_base_len != A->base_len()) {
		cout << "sims::print_basic_orbits: "
				"my_base_len != A->base_len" << endl;
		exit(1);
	}
	for (i = 0 ; i < A->base_len() /* <= j */; i++) {
		print_basic_orbit(i);
	}
}

void sims::print_basic_orbit(
		int i)
{
	int j;

	cout << "basic orbit " << i << " of length " << orbit_len[i] << endl;
	cout << "j : orbit[i][j] : prev[i][j] : label[i][j]" << endl;
	for (j = 0; j < orbit_len[i] /* A->degree */; j++) {
		//coset_rep[i][j];
		//coset_rep_inv(i);
		if (j == orbit_len[i]) {
			cout << "======================================" << endl;
		}
		cout << setw(5) << j << " : "
			<< setw(5) << orbit[i][j] << " : "
			<< setw(5) << prev[i][j] << " : "
			<< setw(5) << label[i][j];
		cout << endl;
	}
	cout << endl;
}

void sims::print_generator_depth_and_perm()
{
	int i;

	cout << "sims::print_generator_depth_and_perm" << endl;
	cout << "i : gen_depth[i] : gen_perm[i]" << endl;
	for (i = 0; i < gens.len; i++) {
		cout << i << " : " << gen_depth[i] << " : " << gen_perm[i] << endl;
	}
	cout << "i : base[i] : nb_gen[i]" << endl;
	for (i = 0; i <= A->base_len(); i++) {
		int pt;

		if (i < A->base_len()) {
			pt = get_orbit(i, 0);
		}
		else {
			pt = -1;
		}
		cout << i << " : " << pt << " : " << nb_gen[i] << endl;
	}
	cout << "sims::print_generator_depth_and_perm done" << endl;
}

void sims::print_group_order(
		std::ostream &ost)
{
	algebra::ring_theory::longinteger_object go;
	group_order(go);
	cout << go;
}

void sims::print_group_order_factored(
		std::ostream &ost)
{
	int i, j, f_first = true;

	j = last_moved_base_point();
	for (i = 0; i <= j; i++) {
		if (f_first) {
			f_first = false;
		}
		else {
			cout << " * ";
		}
		cout << orbit_len[i];
	}
}

void sims::print_generators_at_level_or_below(
		int lvl)
{
	int i, gen_idx;

	cout << "sims::print_generators_at_level_or_below "
			"lvl=" << lvl << ":" << endl;
	for (i = 0; i < nb_gen[lvl]; i++) {
		gen_idx = gen_perm[i];
		cout << "sims::print_generators_at_level_or_below "
				"generator " << i << " gen_idx=" << gen_idx << endl;
		cout << "sims::print_generators_at_level_or_below "
				"generator " << i << ":" << endl;
		A->Group_element->element_print_quick(gens.ith(gen_idx), cout);

		cout << "sims::print_generators_at_level_or_below "
				"generator " << i << " as permutation: ";
		A->Group_element->element_print_as_permutation(gens.ith(gen_idx), cout);
		cout << endl;
	}
}

void sims::write_all_group_elements(
		std::string &fname, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int *Elt;
	//char *elt;
	algebra::ring_theory::longinteger_object go;
	long int i;
	miscellaneous::orbiter_kernel_system::file_io Fio;

	Elt = NEW_int(A->elt_size_in_int);
	//elt = NEW_char(A->coded_elt_size_in_char);
	group_order(go);

	{
		ofstream fp(fname, ios::binary);

		for (i = 0; i < go.as_lint(); i++) {
			element_unrank_lint(i, Elt);
			A->Group_element->element_write_file_fp(
					Elt, fp, 0/* verbose_level*/);
		}
	}
	if (f_v) {
		cout << "written file " << fname << " of size "
				<< Fio.file_size(fname) << endl;
	}
	FREE_int(Elt);
	//FREE_char(elt);
}

void sims::print_all_group_elements_to_file(
		std::string &fname,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int *Elt;
	algebra::ring_theory::longinteger_object go;
	long int i;
	miscellaneous::orbiter_kernel_system::file_io Fio;

	Elt = NEW_int(A->elt_size_in_int);
	group_order(go);

	{
		ofstream fp(fname);
		for (i = 0; i < go.as_lint(); i++) {
			element_unrank_lint(i, Elt);
			fp << "Element " << setw(5) << i << " / "
					<< go.as_int() << endl;
			A->Group_element->element_print(Elt, fp);
			fp << endl;
		}
	}
	if (f_v) {
		cout << "written file " << fname << " of size "
				<< Fio.file_size(fname) << endl;
	}
	FREE_int(Elt);
}

void sims::print_all_group_elements()
{
	int *Elt;
	algebra::ring_theory::longinteger_object go;
	long int i;

	Elt = NEW_int(A->elt_size_in_int);
	group_order(go);

	for (i = 0; i < go.as_lint(); i++) {
		element_unrank_lint(i, Elt);
		cout << "Element " << setw(5) << i << " / "
				<< go.as_int() << ":" << endl;
		A->Group_element->element_print(Elt, cout);
		cout << endl;
		A->Group_element->element_print_as_permutation(Elt, cout);
		cout << endl;
	}
	FREE_int(Elt);
}

void sims::print_all_group_elements_tex(
		std::ostream &ost,
		int f_override_action, actions::action *A_special)
{
	int *Elt;
	algebra::ring_theory::longinteger_object go;
	long int i, ord;
	long int goi;
	int *Order;
	actions::action *A1;

	Elt = NEW_int(A->elt_size_in_int);
	group_order(go);

	goi = go.as_lint();

	Order = NEW_int(goi);

	ost << "Group elements in action ";
	ost << "$";
	if (f_override_action) {
		A1 = A_special;
	}
	else {
		A1 = A;
	}
	ost << A1->label_tex;
	ost << "$\\\\" << endl;

	for (i = 0; i < goi; i++) {
		element_unrank_lint(i, Elt);

		ord = A1->Group_element->element_order(Elt);
		ost << "Element " << setw(5) << i << " / "
				<< go.as_int() << " of order " << ord << ":" << endl;

		//A1->print_one_element_tex(ost,
		//		Elt, f_with_permutation);


		ost << "$$" << endl;
		A->Group_element->element_print_latex(Elt, ost);
		ost << "$$" << endl;

		Order[i] = ord;
	}

	miscellaneous::data_structures::tally T;

	T.init(Order, goi, false, 0 /*verbose_level*/);

	ost << "Order structure:\\\\" << endl;
	ost << "$" << endl;
	T.print_file_tex_we_are_in_math_mode(ost, true /* f_backwards */);
	ost << "$" << endl;
	ost << "\\\\" << endl;


	FREE_int(Elt);

}

void sims::print_all_group_elements_tree(
		std::ostream &ost)
{
	int *Elt;
	algebra::ring_theory::longinteger_object go;
	long int i;
	int j;
	int offset = 1;

	Elt = NEW_int(A->elt_size_in_int);
	group_order(go);


	int *perm;

	perm = NEW_int(A->degree);


	for (i = 0; i < go.as_lint(); i++) {
		element_unrank_lint(i, Elt);

#if 0
		ord = A->element_order(Elt);
		ost << "Element " << setw(5) << i << " / "
				<< go.as_int() << " of order " << ord << ":" << endl;
		ost << "$$" << endl;
		A->element_print_latex(Elt, ost);
		ost << "$$" << endl;
		//A->element_print_as_permutation(Elt, cout);
		//cout << endl;
#else
		A->Group_element->compute_permutation(
				Elt,
				perm, 0 /*verbose_level*/);
		ost << A->degree;
		for (j = 0; j < A->degree; j++) {
			ost << " " << perm[j] + offset;
		}
		ost << endl;

		//A->element_print_as_permutation(Elt, cout);
		//cout << endl;

#endif
	}

	FREE_int(perm);
	FREE_int(Elt);
}



void sims::print_all_group_elements_with_permutations_tex(
		std::ostream &ost)
{
	int *Elt;
	algebra::ring_theory::longinteger_object go;
	long int i, ord;

	Elt = NEW_int(A->elt_size_in_int);
	group_order(go);


	for (i = 0; i < go.as_lint(); i++) {
		element_unrank_lint(i, Elt);

		ord = A->Group_element->element_order(Elt);
		ost << "Element " << setw(5) << i << " / "
				<< go.as_int() << " of order " << ord << ":" << endl;
		ost << "$$" << endl;
		ost << "\\begin{array}{c}" << endl;
		A->Group_element->element_print_latex(Elt, ost);
		ost << "\\\\" << endl;
		A->Group_element->element_print_as_permutation(Elt, ost);
		ost << "\\\\" << endl;
		ost << "\\end{array}" << endl;
		ost << "$$" << endl;
		//cout << endl;
	}
	FREE_int(Elt);
}



void sims::print_all_group_elements_as_permutations()
{
	int *Elt;
	algebra::ring_theory::longinteger_object go;
	long int i;

	Elt = NEW_int(A->elt_size_in_int);
	group_order(go);

	for (i = 0; i < go.as_lint(); i++) {
		element_unrank_lint(i, Elt);
		cout << "Element " << setw(5) << i << " / "
				<< go.as_int() << ":" << endl;
		//A->element_print(Elt, cout);
		//cout << endl;
		A->Group_element->element_print_as_permutation(Elt, cout);
		cout << endl;
	}
	FREE_int(Elt);
}

void sims::print_all_group_elements_as_permutations_in_special_action(
		actions::action *A_special)
{
	int *Elt;
	algebra::ring_theory::longinteger_object go;
	long int i;

	Elt = NEW_int(A->elt_size_in_int);
	group_order(go);

	for (i = 0; i < go.as_lint(); i++) {
		element_unrank_lint(i, Elt);
		cout << "Element " << setw(5) << i << " / "
				<< go.as_int() << ":" << endl;
		A->Group_element->element_print(Elt, cout);
		cout << endl;
		A_special->Group_element->element_print_as_permutation(Elt, cout);
		cout << endl;
	}
	FREE_int(Elt);
}

void sims::print_all_transversal_elements()
{
	int *Elt;
	algebra::ring_theory::longinteger_object go;
	int i, j, ii;

	Elt = NEW_int(A->elt_size_in_int);
	group_order(go);

	for (i = A->base_len() - 1; i >= 0; i--) {

		for (j = 0; j < A->transversal_length_i(i); j++) {

			if (j == 0 && i < A->base_len() - 1) {
				// skip the identity in the upper transversals
				continue;
			}

			Int_vec_zero(path, A->base_len());
			path[i] = j;

			element_from_path(Elt, 0 /* verbose_level */);

			for (ii = 0; ii < A->base_len(); ii++) {
				cout << setw(5) << path[ii] << " ";
			}
			cout << endl;
			A->Group_element->element_print(Elt, cout);
			cout << endl;
			A->Group_element->element_print_as_permutation(Elt, cout);
			cout << endl;
		}
	}
	FREE_int(Elt);
}

void sims::report_base_and_orbit_len(
		std::ostream &ost, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "sims::report_base_and_orbit_len" << endl;
	}

	int i;

	if (f_v) {
		cout << "Base = \\\\" << endl;
		for (i = 0; i < A->base_len(); i++) {
			string s1;

			s1 = A->Group_element->stringify_point(
					A->base_i(i), verbose_level - 1);
			cout << i << " : " << A->base_i(i) << " = " << s1 << "\\\\" << endl;
		}
	}

	ost << "Base = \\\\" << endl;
	for (i = 0; i < A->base_len(); i++) {
		string s1;

		s1 = A->Group_element->stringify_point(
				A->base_i(i), verbose_level - 1);
		ost << i << " : " << A->base_i(i) << " = " << s1 << "\\\\" << endl;
	}

	if (f_v) {
		cout << "orbit\\_len = ";
		for (i = 0; i < A->base_len(); i++) {
			cout << orbit_len[i] << " ";
		}
		cout << "\\\\" << endl;

	}

	ost << "orbit\\_len = ";
	for (i = 0; i < A->base_len(); i++) {
		ost << orbit_len[i] << " ";
	}
	ost << "\\\\" << endl;


	if (f_v) {
		cout << "sims::report_base_and_orbit_len done" << endl;
	}
}

void sims::report_all_group_elements_to_file(
		std::string &label, std::string &label_tex,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "sims::report_all_group_elements_to_file" << endl;
	}


	string fname;
	string title;
	string author, extra_praeamble;

	title = "The elements of the group $" + label_tex + "$";
	author = "";

	fname = label + "_elements.tex";

	if (f_v) {
		cout << "sims::report_all_group_elements_to_file fname = " << fname << endl;
	}

	{

		ofstream ost(fname);




		miscellaneous::l1_interfaces::latex_interface L;

		L.head(ost,
				false /* f_book*/,
				true /* f_title */,
				title, author,
				false /* f_toc */,
				false /* f_landscape */,
				true /* f_12pt */,
				true /* f_enlarged_page */,
				true /* f_pagenumbers */,
				extra_praeamble /* extra_praeamble */);



		if (f_v) {
			cout << "sims::report_all_group_elements_to_file "
					"before report_all_group_elements" << endl;
		}



		report_all_group_elements(
			ost, verbose_level);


		if (f_v) {
			cout << "sims::report_all_group_elements_to_file "
					"after report_all_group_elements" << endl;
		}


		L.foot(ost);

	}
	miscellaneous::orbiter_kernel_system::file_io Fio;

	if (f_v) {
		cout << "sims::report_all_group_elements_to_file "
				"written file " << fname << " of size "
				<< Fio.file_size(fname) << endl;
	}

	if (f_v) {
		cout << "sims::report_all_group_elements_to_file done" << endl;
	}
}

void sims::report_all_group_elements(
		std::ostream &ost, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "sims::report_all_group_elements" << endl;
	}

	int *Elt;
	algebra::ring_theory::longinteger_object go;
	int i;

	Elt = NEW_int(A->elt_size_in_int);
	group_order(go);
	if (f_v) {
		cout << "sims::report_all_group_elements go = " << go << endl;
	}

	ost << "go = " << go << "\\\\" << endl;


	if (f_v) {
		cout << "sims::report_all_group_elements before report_base_and_orbit_len" << endl;
	}

	report_base_and_orbit_len(ost, verbose_level);

	if (f_v) {
		cout << "sims::report_all_group_elements after report_base_and_orbit_len" << endl;
	}

	ost << "Generators \\\\" << endl;
	if (f_v) {
		cout << "sims::report_all_group_elements before print_generators_tex" << endl;
	}
	print_generators_tex(ost);
	if (f_v) {
		cout << "sims::report_all_group_elements after print_generators_tex" << endl;
	}



	for (i = 0; i < go.as_lint(); i++) {

		element_unrank_lint(i, Elt);



		if (f_v) {
			cout << "sims::report_all_group_elements" << endl;
			cout << "Element " << i << "\\\\" << endl;
		}

		ost << "Element " << i;
		ost << " : " << endl;

		if (f_v) {
			A->Group_element->element_print_latex(Elt, cout);
		}
		ost << "$" << endl;
		//A->Group_element->element_print_latex(Elt, ost);
		A->Group_element->element_print_as_permutation(Elt, ost);
		ost << "$" << "\\\\" << endl;
		//A->Group_element->element_print_as_permutation(Elt, ost);
		//ost << endl;

	}
	FREE_int(Elt);

	if (f_v) {
		cout << "sims::report_all_group_elements done" << endl;
	}
}


void sims::report_all_transversal_elements(
		std::ostream &ost, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "sims::report_all_transversal_elements" << endl;
	}

	algebra::ring_theory::longinteger_object go;
	int i;

	group_order(go);

	if (f_v) {
		cout << "sims::report_all_transversal_elements go = " << go << endl;
	}

	ost << "go = " << go << "\\\\" << endl;


	report_base_and_orbit_len(ost, verbose_level);

	ost << "Generators \\\\" << endl;
	print_generators_tex(ost);


	if (A->base_len() != my_base_len) {
		ost << "warning! base len mismatch \\\\" << endl;
		ost << "A base len" << A->base_len() << " \\\\" << endl;
		ost << "my base len" << my_base_len << " \\\\" << endl;
	}

	ost << "Basic orbits:\\\\" << endl;

	for (i = 0; i < my_base_len; i++) {

		ost << "Basic orbit " << i << ":\\\\" << endl;
		report_basic_orbit_elements_only(
				ost, i, verbose_level);
	}



	ost << "Orbit transversals:\\\\" << endl;


	for (i = my_base_len - 1; i >= 0; i--) {


		report_basic_orbit_elements_only(
				ost, i, verbose_level);


		report_basic_orbit_transversal(
				ost, i, verbose_level);


	}

	if (f_v) {
		cout << "sims::report_all_transversal_elements done" << endl;
	}
}

void sims::report_basic_orbit_transversal(
		std::ostream &ost, int i, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "sims::report_basic_orbit_transversal" << endl;
	}

	int *Elt;

	Elt = NEW_int(A->elt_size_in_int);


	ost << "The orbit transversal is:\\\\" << endl;

	int j;


	for (j = 0; j < orbit_len[i]; j++) {

#if 0
		if (j == 0 && i < orbit_len[i] - 1) {
			// skip the identity in the upper transversals
			continue;
		}
#endif

		Int_vec_zero(path, A->base_len());
		path[i] = j;

		if (f_v) {
			cout << "sims::report_basic_orbit_transversal "
					"before element_from_path Level " << i << " coset " << j << endl;
		}

		element_from_path(
				Elt, 0 /* verbose_level */);

		if (f_v) {
			cout << "sims::report_basic_orbit_transversal "
					"after element_from_path Level " << i << " coset " << j << endl;
		}


		if (f_v) {
			int ii;

			cout << "sims::report_basic_orbit_transversal" << endl;
			cout << "Level " << i << " coset " << j << " / " << orbit_len[i] << " : path= ";
			for (ii = 0; ii < A->base_len(); ii++) {
				cout << setw(5) << path[ii] << " ";
			}
			cout << "\\\\" << endl;
		}

		ost << "Level " << i << " coset " << j << " : path= ";

		int ii;

		for (ii = 0; ii < my_base_len /*A->base_len()*/; ii++) {
			ost << setw(5) << path[ii] << " ";
		}
		ost << "\\\\" << endl;

		string s1, s2;

		s1 = A->Group_element->stringify_point(
				A->base_i(i), verbose_level - 1);

		s2 = A->Group_element->stringify_point(
				orbit[i][j] /*A->orbit_ij(i, j)*/, verbose_level - 1);

		if (f_v) {
			cout << "$" << A->base_i(i) << " \\mapsto " << orbit[i][j] /*A->orbit_ij(i, j)*/ << "$\\\\" << endl;
			cout << "$(" << s1 << ") \\mapsto (" << s2 << ")$\\\\" << endl;
		}
		ost << "$" << A->base_i(i) << " \\mapsto " << orbit[i][j] /*A->orbit_ij(i, j)*/ << "$\\\\" << endl;
		ost << "$(" << s1 << ") \\mapsto (" << s2 << ")$\\\\" << endl;

		if (f_v) {
			A->Group_element->element_print_latex(Elt, cout);
		}
		ost << "$" << endl;
		A->Group_element->element_print_latex(Elt, ost);
		ost << "$" << endl;
		ost << endl;
		//A->Group_element->element_print_as_permutation(Elt, ost);
		//ost << endl;
	}
	FREE_int(Elt);

}

void sims::report_basic_orbit_elements_only(
		std::ostream &ost, int i, int verbose_level)
{
	string s_base_pt, s_image_point;

	s_base_pt = A->Group_element->stringify_point(
			A->base_i(i), verbose_level - 1);

	ost << "orbit " << i << "\\\\" << endl;
	ost << "base point: $" << A->base_i(i) << "= (" << s_base_pt << ")$\\\\" << endl;
	ost << "basic orbit has size " << orbit_len[i] << "\\\\" << endl;
	ost << "basic orbit elements:\\\\" << endl;

	int j;

	for (j = 0; j < orbit_len[i]; j++) {
		s_image_point = A->Group_element->stringify_point(
			orbit[i][j] /*A->orbit_ij(i, j)*/, verbose_level - 1);
		ost << "element $" << j << "$ is point $" << orbit[i][j] << "= (" << s_image_point << ")$\\\\" << endl;
	}

}

void sims::save_list_of_elements(
		std::string &fname, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int *Elt1;
	long int goi, i;
	algebra::ring_theory::longinteger_object go;
	miscellaneous::orbiter_kernel_system::file_io Fio;

	group_order(go);
	goi = go.as_lint();
	if (f_v) {
		cout << "sims::save_list_of_elements saving "
				<< goi << " elements to file " << fname << endl;
	}
	Elt1 = NEW_int(A->elt_size_in_int);

	{
		ofstream fp(fname, ios::binary);

		for (i = 0; i < goi; i++) {
			element_unrank_lint(i, Elt1);
			//cout << "element " << i << ":" << endl;
			//A->element_print(Elt1, cout);
			A->Group_element->element_write_file_fp(
					Elt1, fp, 0/* verbose_level*/);
			//A->element_print_as_permutation(Elt1, cout);
			//AA.print_as_permutation(cout, Elt1);
			//cout << endl;
		}
	}
	FREE_int(Elt1);
	if (f_v) {
		cout << "written file " << fname << " of size "
				<< Fio.file_size(fname) << endl;
	}
}

void sims::read_list_of_elements(
		actions::action *A,
		std::string &fname,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int *Elt1, *Elt2;
	int goi, i;
	miscellaneous::orbiter_kernel_system::file_io Fio;

	goi = Fio.file_size(fname) / A->coded_elt_size_in_char;
	if (f_v) {
		cout << "sims::read_list_of_elements reading "
				<< goi << " elements from file " << fname << endl;
	}
	Elt1 = NEW_int(A->elt_size_in_int);
	Elt2 = NEW_int(A->elt_size_in_int);

	init(A, verbose_level - 2);
	init_trivial_group(verbose_level - 1);

	{
		ifstream fp(fname, ios::binary);

		for (i = 0; i < goi; i++) {
			A->Group_element->element_read_file_fp(Elt1, fp, 0/* verbose_level*/);
			//cout << "element " << i << ":" << endl;
			//A->element_print(Elt1, cout);
			strip_and_add(Elt1, Elt2, verbose_level - 1);
		}
	}

	FREE_int(Elt1);
	FREE_int(Elt2);
	if (f_v) {
		cout << "read file " << fname << " of size "
				<< Fio.file_size(fname) << endl;
	}
}



void sims::report(
		std::ostream &ost,
		std::string &prefix,
		miscellaneous::graphics::draw_options *LG_Draw_options,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "sims::report" << endl;
		cout << "sims::report prefix=" << prefix << endl;
		cout << "sims::report verbose_level=" << verbose_level << endl;
	}
	//int i;

	ost << endl << "\\subsection*{Stabilizer chain}" << endl << endl;
	ost << endl;

	ost << "sims::report\\\\" << endl;


	report_subgroup_chain_table(ost);


	int orbit_idx;

	for (orbit_idx = 0; orbit_idx < my_base_len; orbit_idx++) {

		if (f_v) {
			cout << "sims::report tree " << orbit_idx << " / " << my_base_len << endl;
		}

		if (orbit_len[orbit_idx] < 1000 && orbit_len[orbit_idx] > 1) {

			ost << endl << "\\subsection*{Basic Orbit " << orbit_idx << "}" << endl << endl;


			if (f_v) {
				cout << "sims::report before report_basic_orbit" << endl;
			}
			report_basic_orbit(
					ost,
					prefix,
					LG_Draw_options,
					orbit_idx, verbose_level - 2);
			if (f_v) {
				cout << "sims::report after report_basic_orbit" << endl;
			}
		}
		ost << "\\bigskip" << endl;
		if (f_v) {
			cout << "sims::report tree " << orbit_idx << " / " << my_base_len << " done" << endl;
		}

	}

	ost << "\\bigskip" << endl;

	ost << "\\section*{Transversal Elements}" << endl;

	if (f_v) {
		cout << "sims::report before report_all_transversal_elements" << endl;
	}
	report_all_transversal_elements(
			ost, verbose_level);
	if (f_v) {
		cout << "sims::report after report_all_transversal_elements" << endl;
	}

	ost << "\\bigskip" << endl;


	if (f_v) {
		cout << "sims::report done" << endl;
	}
}

void sims::report_subgroup_chain_table(
		std::ostream &ost)
{
	ost << "$$" << endl;
	ost << "\\begin{array}{|c|c|c|c|}" << endl;
	ost << "\\hline" << endl;
	ost << "\\mbox{Level} & "
			"\\mbox{Base pt} & "
			"\\mbox{Orbit length} & "
			"\\mbox{Subgroup order}\\\\" << endl;
	ost << "\\hline" << endl;
	ost << "\\hline" << endl;
	for (int i = 0; i < my_base_len; i++) {

		algebra::ring_theory::longinteger_object go;

		subgroup_order_verbose(go, i, false /*verbose_level*/);

		ost << i << " & " << get_orbit(i, 0) << " & " << get_orbit_length(i) << " & ";
		go.print_not_scientific(ost);
		ost << "\\\\" << endl;
		ost << "\\hline" << endl;
	}

	ost << my_base_len << " &  &  & 1 \\\\" << endl;

	ost << "\\hline" << endl;

	ost << "\\end{array}" << endl;
	ost << "$$" << endl;

}

void sims::report_basic_orbit(
		std::ostream &ost,
		std::string &prefix,
		miscellaneous::graphics::draw_options *LG_Draw_options,
		int orbit_idx, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "sims::report_basic_orbit orbit_idx = " << orbit_idx << endl;
	}

	miscellaneous::data_structures::algorithms Algorithms;

	string fname_base;

	fname_base = prefix + "_sims_" + std::to_string(orbit_idx);

	if (f_v) {
		cout << "sims::report_basic_orbit "
				"before Algorithms.make_and_draw_tree" << endl;
	}

	Algorithms.make_and_draw_tree(
			fname_base,
			orbit_len[orbit_idx],
			orbit[orbit_idx],
			prev[orbit_idx],
			true /* f_use_pts_inv */,
			orbit_inv[orbit_idx],
			LG_Draw_options,
			verbose_level);

	if (f_v) {
		cout << "sims::report_basic_orbit "
				"after Algorithms.make_and_draw_tree" << endl;
	}


#if 0
	{
		combinatorics::graph_theory::layered_graph *LG;

		if (f_v) {
			cout << "sims::report_basic_orbit "
					"before Algorithms.make_layered_graph_for_schreier_vector_tree" << endl;
		}
		Algorithms.make_layered_graph_for_schreier_vector_tree(
			orbit_len[orbit_idx],
			orbit[orbit_idx],
			prev[orbit_idx],
			true /* f_use_pts_inv */,
			orbit_inv[orbit_idx],
			fname_base,
			LG,
			verbose_level - 3);
		if (f_v) {
			cout << "sims::report_basic_orbit "
					"after Algorithms.make_layered_graph_for_schreier_vector_tree" << endl;
		}


		if (f_v) {
			cout << "sims::report_basic_orbit "
					"before LG->place" << endl;
		}
		LG->place_with_y_stretch(0.5, verbose_level);
		if (f_v) {
			cout << "sims::report_basic_orbit "
					"after LG->place" << endl;
		}
		if (f_v) {
			cout << "sims::report_basic_orbit "
					"before LG->create_spanning_tree" << endl;
		}
		LG->create_spanning_tree(
				true /* f_place_x */, verbose_level);
		if (f_v) {
			cout << "sims::report_basic_orbit "
					"after LG->create_spanning_tree" << endl;
		}


		string fname;

		fname = fname_base + ".layered_graph";



		LG->write_file(fname, 0 /*verbose_level*/);
		LG->draw_with_options(fname_base, LG_Draw_options,
				0 /* verbose_level */);


		FREE_OBJECT(LG);
	}
#endif

	ost << "\\input " << fname_base << ".tex" << endl;
	ost << endl;

	std::vector<int> Orb;
	int *Orbit_elements;

	if (f_v) {
		cout << "sims::report_basic_orbit before get_orbit" << endl;
	}
	get_orbit(orbit_idx, Orb, verbose_level - 2);
	if (f_v) {
		cout << "sims::report_basic_orbit after get_orbit" << endl;
	}

	ost << "Basic orbit " << orbit_idx
			<< " has size " << Orb.size() << "\\\\" << endl;

	Orbit_elements = NEW_int(Orb.size());

	int i;

	for (i = 0; i < Orb.size(); i++) {
		Orbit_elements[i] = Orb[i];
	}

	miscellaneous::data_structures::sorting Sorting;

	Sorting.int_vec_heapsort(Orbit_elements, Orb.size());

	for (i = 0; i < Orb.size(); i++) {
		ost << Orbit_elements[i];
		if (i < Orb.size() - 1) {
			ost << ", ";
		}
	}
	ost << "\\\\" << endl;
	FREE_int(Orbit_elements);

	if (f_v) {
		cout << "sims::report_basic_orbit orbit_idx = " << orbit_idx << " done" << endl;
	}
}


}}}

