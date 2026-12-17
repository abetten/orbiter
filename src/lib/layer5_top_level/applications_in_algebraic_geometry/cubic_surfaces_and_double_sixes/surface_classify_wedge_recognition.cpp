/*
 * surface_classify_wedge_recognition.cpp
 *
 *  Created on: Feb 17, 2023
 *      Author: betten
 */



#include "../../../orbiter.h"

using namespace std;

namespace orbiter {
namespace layer5_applications {
namespace applications_in_algebraic_geometry {
namespace cubic_surfaces_and_double_sixes {




void surface_classify_wedge::test_isomorphism(
		std::string &surface1_label,
		std::string &surface2_label,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "surface_classify_wedge::test_isomorphism "
				"surface1=" << surface1_label
				<< " surface2=" << surface2_label << endl;
	}


	applications_in_algebraic_geometry::cubic_surfaces_in_general::surface_create *SC1;
	applications_in_algebraic_geometry::cubic_surfaces_in_general::surface_create *SC2;

	SC1 = Get_object_of_cubic_surface(surface1_label);
	SC2 = Get_object_of_cubic_surface(surface2_label);


	int isomorphic_to1;
	int isomorphic_to2;
	int *Elt_isomorphism_1to2;
	int *Elt_isomorphism_1to2_inv;

	Elt_isomorphism_1to2 = NEW_int(A->elt_size_in_int);
	Elt_isomorphism_1to2_inv = NEW_int(A->elt_size_in_int);

	int c;

	if (f_v) {
		cout << "surface_classify_wedge::test_isomorphism "
				"before isomorphism_test_pairwise" << endl;
	}
	c = isomorphism_test_pairwise(
			SC1, SC2,
			isomorphic_to1, isomorphic_to2,
			Elt_isomorphism_1to2,
			verbose_level);
	if (f_v) {
		cout << "surface_classify_wedge::test_isomorphism "
				"after isomorphism_test_pairwise" << endl;
	}

	A->Group_element->element_invert(
			Elt_isomorphism_1to2,
			Elt_isomorphism_1to2_inv,
			0 /* verbose_level */);

	if (c) {

		if (f_v) {
			cout << "The surfaces are isomorphic, "
					"an isomorphism from the first surface to the second is given by" << endl;
			A->Group_element->element_print(Elt_isomorphism_1to2, cout);
			cout << "The surfaces belongs to iso type "
					<< isomorphic_to1 << endl;
			cout << "The inverse isomorphism is given by" << endl;
			A->Group_element->element_print(Elt_isomorphism_1to2_inv, cout);
			cout << "The surfaces belongs to iso type "
					<< isomorphic_to1 << endl;
		}
	}
	else {
		if (f_v) {
			cout << "The surfaces are NOT isomorphic." << endl;
			cout << "surface 1 belongs to iso type "
					<< isomorphic_to1 << endl;
			cout << "surface 2 belongs to iso type "
					<< isomorphic_to2 << endl;
		}
	}

	FREE_int(Elt_isomorphism_1to2);
	FREE_int(Elt_isomorphism_1to2_inv);

	if (f_v) {
		cout << "surface_classify_wedge::test_isomorphism done" << endl;
	}
}


int surface_classify_wedge::isomorphism_test_pairwise(
		cubic_surfaces_in_general::surface_create *SC1,
		cubic_surfaces_in_general::surface_create *SC2,
	int &isomorphic_to1, int &isomorphic_to2,
	int *Elt_isomorphism_1to2,
	int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int *Elt1, *Elt2, *Elt3;
	int ret;
	miscellaneous::data_structures::sorting Sorting;

	if (f_v) {
		cout << "surface_classify_wedge::isomorphism_test_pairwise" << endl;
	}
	int *coeff1;
	int *coeff2;

	coeff1 = SC1->SO->Variety_object->eqn;
	coeff2 = SC2->SO->Variety_object->eqn;
	Elt1 = NEW_int(A->elt_size_in_int);
	Elt2 = NEW_int(A->elt_size_in_int);
	Elt3 = NEW_int(A->elt_size_in_int);
	if (f_v) {
		cout << "surface_classify_wedge::isomorphism_test_pairwise "
				"before identify_surface (1)" << endl;
	}
	identify_surface(
		coeff1,
		isomorphic_to1, Elt1,
		verbose_level - 1);
	if (f_v) {
		cout << "surface_classify_wedge::isomorphism_test_pairwise "
				"after identify_surface (1)" << endl;
	}

	if (f_v) {
		cout << "surface_classify_wedge::isomorphism_test_pairwise "
				"before identify_surface (2)" << endl;
	}
	identify_surface(
		coeff2,
		isomorphic_to2, Elt2,
		verbose_level - 1);
	if (f_v) {
		cout << "surface_classify_wedge::isomorphism_test_pairwise "
				"after identify_surface (2)" << endl;
	}

	if (isomorphic_to1 != isomorphic_to2) {
		ret = false;
		if (f_v) {
			cout << "surface_classify_wedge::isomorphism_test_pairwise "
					"not isomorphic" << endl;
		}
	}
	else {
		ret = true;
		if (f_v) {
			cout << "surface_classify_wedge::isomorphism_test_pairwise "
					"they are isomorphic" << endl;
		}
		A->Group_element->element_invert(Elt2, Elt3, 0);
		A->Group_element->element_mult(Elt1, Elt3, Elt_isomorphism_1to2, 0);
		if (f_v) {
			cout << "an isomorphism from surface1 to surface2 is" << endl;
			A->Group_element->element_print(Elt_isomorphism_1to2, cout);
		}
		algebra::basic_algebra::matrix_group *mtx;

		mtx = A->G.matrix_grp;

		if (f_v) {
			cout << "testing the isomorphism" << endl;
			A->Group_element->element_print(Elt_isomorphism_1to2, cout);
			cout << "from: ";
			Int_vec_print(cout, coeff1, 20);
			cout << endl;
			cout << "to  : ";
			Int_vec_print(cout, coeff2, 20);
			cout << endl;
		}
		A->Group_element->element_invert(Elt_isomorphism_1to2, Elt1, 0);
		if (f_v) {
			cout << "the inverse element is" << endl;
			A->Group_element->element_print(Elt1, cout);
		}
		int coeff3[20];
		int coeff4[20];
		mtx->Element->substitute_surface_equation(
				Elt1,
				coeff1, coeff3, Surf,
				verbose_level - 1);

		Int_vec_copy(coeff2, coeff4, 20);
		F->Projective_space_basic->PG_element_normalize_from_front(
				coeff3, 1,
				Surf->PolynomialDomains->nb_monomials);
		F->Projective_space_basic->PG_element_normalize_from_front(
				coeff4, 1,
				Surf->PolynomialDomains->nb_monomials);

		if (f_v) {
			cout << "after substitution, normalized" << endl;
			cout << "    : ";
			Int_vec_print(cout, coeff3, 20);
			cout << endl;
			cout << "coeff2, normalized" << endl;
			cout << "    : ";
			Int_vec_print(cout, coeff4, 20);
			cout << endl;
		}
		if (Sorting.int_vec_compare(coeff3, coeff4, 20)) {
			cout << "The surface equations are not equal. That is bad." << endl;
			exit(1);
		}
	}

	FREE_int(Elt1);
	FREE_int(Elt2);
	FREE_int(Elt3);
	if (f_v) {
		cout << "surface_classify_wedge::isomorphism_test_pairwise done" << endl;
	}
	return ret;
}


void surface_classify_wedge::recognition(
		std::string &surface_label,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "surface_classify_wedge::recognition "
				"surface_label = " << surface_label << endl;
	}

	applications_in_algebraic_geometry::cubic_surfaces_in_general::surface_create *SC;

	SC = Get_object_of_cubic_surface(surface_label);


	int isomorphic_to;
	int *Elt_isomorphism;

	Elt_isomorphism = NEW_int(A->elt_size_in_int);
	if (f_v) {
		cout << "surface_classify_wedge::recognition "
				"before identify_surface" << endl;
	}
	identify_surface(
		SC->SO->Variety_object->eqn,
		isomorphic_to, Elt_isomorphism,
		verbose_level);
	if (f_v) {
		cout << "surface_classify_wedge::recognition "
				"after identify_surface" << endl;
	}
	if (f_v) {
		cout << "surface_classify_wedge::recognition "
				"surface belongs to iso type "
				<< isomorphic_to << endl;
	}

	groups::strong_generators *SG;
	groups::strong_generators *SG0;

	SG = NEW_OBJECT(groups::strong_generators);
	SG0 = NEW_OBJECT(groups::strong_generators);
	if (f_v) {
		cout << "surface_classify_wedge::recognition "
				"before SG->stabilizer_of_cubic_surface_from_catalogue" << endl;
	}
	SG->stabilizer_of_cubic_surface_from_catalogue(
		Surf_A->A,
		F, isomorphic_to,
		verbose_level);
	if (f_v) {
		cout << "surface_classify_wedge::recognition "
				"after SG->stabilizer_of_cubic_surface_from_catalogue" << endl;
	}

	SG0->init_generators_for_the_conjugate_group_aGav(
			SG, Elt_isomorphism, verbose_level);
	algebra::ring_theory::longinteger_object go;

	SG0->group_order(go);
	if (f_v) {
		cout << "surface_classify_wedge::recognition "
				"The full stabilizer has order " << go << endl;
		cout << "surface_classify_wedge::recognition "
				"And is generated by" << endl;
		SG0->print_generators_tex(cout);
	}
	if (f_v) {
		cout << "surface_classify_wedge::recognition done" << endl;
	}
}


void surface_classify_wedge::identify_surface(
	int *coeff_of_given_surface,
	int &isomorphic_to, int *Elt_isomorphism,
	int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "surface_classify_wedge::identify_surface" << endl;
	}

	identify_cubic_surface *Identify;

	Identify = NEW_OBJECT(identify_cubic_surface);

	if (f_v) {
		cout << "surface_classify_wedge::identify_surface "
				"before Identify->identify" << endl;
	}
	Identify->identify(
			this,
			coeff_of_given_surface,
			verbose_level);
	if (f_v) {
		cout << "surface_classify_wedge::identify_surface "
				"after Identify->identify" << endl;
	}

	isomorphic_to = Identify->isomorphic_to;

	A->Group_element->element_move(
			Identify->Elt_isomorphism, Elt_isomorphism, 0);

	if (f_v) {
		cout << "surface_classify_wedge::identify_surface "
				"Elt_isomorphism = " << endl;
		A->Group_element->print_quick(
				cout, Elt_isomorphism);
	}



	if (f_v) {
		cout << "surface_classify_wedge::identify_surface done" << endl;
	}
}



void surface_classify_wedge::sweep_Cayley(
		int f_break_early,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "surface_classify_wedge::sweep_Cayley" << endl;
	}
	int isomorphic_to;
	int *Elt_isomorphism;

	Elt_isomorphism = NEW_int(A->elt_size_in_int);


	int k, l, m, n;
	int q4 = q * q * q * q;
	int nb_iso;

	combinatorics::knowledge_base::knowledge_base K;

	nb_iso = K.cubic_surface_nb_reps(q);


	string *Table;
	string *Table_reverse;

	int max_nb_rows1 = q4;
	int max_nb_rows2 = nb_iso;
	int nb_cols1 = 3;
	int nb_cols2 = 3;

	int cnt = 0;
	int nb_identified = 0;


	Table = new string [max_nb_rows1 * nb_cols1];
	Table_reverse = new string [max_nb_rows2 * nb_cols2];


	// l,m,n must be nonzero


	for (k = 0; k < q; k++) {
		for (l = 1; l < q; l++) {
			for (m = 1; m < q; m++) {
				for (n = 1; n < q; n++) {


					cubic_surfaces_in_general::surface_create_description Descr;
					cubic_surfaces_in_general::surface_create *SC;

					SC = NEW_OBJECT(cubic_surfaces_in_general::surface_create);

					Descr.f_Cayley_form = true;
					Descr.Cayley_form_k = k;
					Descr.Cayley_form_l = l;
					Descr.Cayley_form_m = m;
					Descr.Cayley_form_n = n;

					Descr.f_space_pointer = true;
					Descr.space_pointer = PA;

					if (f_v) {
						cout << "k=" << k << " l=" << l << " m=" << m
								<< " n=" << n << " before SC->init" << endl;
					}
					SC->init(
							&Descr, 0 /*verbose_level*/);

					if (false) {
						cout << "after SC->init" << endl;
					}

					if (SC->SO->Variety_object->Line_sets->Set_size[0] == 27) {

						identify_surface(
							SC->SO->Variety_object->eqn,
							isomorphic_to, Elt_isomorphism,
							verbose_level);

						if (f_v) {
							cout << "surface " << SC->SO->label_txt
									<< " belongs to iso type " << isomorphic_to << endl;
						}

						int klmn[4];

						klmn[0] = k;
						klmn[1] = l;
						klmn[2] = m;
						klmn[3] = n;

						Table[cnt * nb_cols1 + 0] = std::to_string(cnt);
						Table[cnt * nb_cols1 + 1] = "\"" + Int_vec_stringify(klmn, 4) + "\"";
						Table[cnt * nb_cols1 + 2] = std::to_string(isomorphic_to);




						if (Table_reverse[isomorphic_to * nb_cols2 + 0].length() == 0) {
							Table_reverse[isomorphic_to * nb_cols2 + 0] = std::to_string(isomorphic_to);
							Table_reverse[isomorphic_to * nb_cols2 + 1] = std::to_string(cnt);
							Table_reverse[isomorphic_to * nb_cols2 + 2] = "\"" + Int_vec_stringify(klmn, 4) + "\"";
							nb_identified++;
						}

						cnt++;

					}

					FREE_OBJECT(SC);

					if (f_break_early && nb_identified == nb_iso) {
						break;
					}

				}
				if (f_break_early && nb_identified == nb_iso) {
					break;
				}
			}
			if (f_break_early && nb_identified == nb_iso) {
				break;
			}
		}
		if (f_break_early && nb_identified == nb_iso) {
			break;
		}
	}

	int nb_rows1, nb_rows2;

	nb_rows1 = cnt;
	nb_rows2 = max_nb_rows2;

	string fname;

	fname = "Cayley_q" + std::to_string(q) + ".csv";

	miscellaneous::orbiter_kernel_system::file_io Fio;

	std::string headings1;


	headings1 = "Cnt,KLMN,Iso";


	Fio.Csv_file_support->write_table_of_strings(
			fname,
			nb_rows1, nb_cols1, Table,
			headings1,
			verbose_level);



	fname = "Cayley_reverse_q" + std::to_string(q) + ".csv";


	std::string headings2;


	headings2 = "iso,Cnt,KLMN";


	Fio.Csv_file_support->write_table_of_strings(
			fname,
			nb_rows2, nb_cols2, Table_reverse,
			headings2,
			verbose_level);



	delete [] Table;
	delete [] Table_reverse;

	FREE_int(Elt_isomorphism);

	if (f_v) {
		cout << "surface_classify_wedge::sweep_Cayley "
				"nb_identified = " << nb_identified << " nb_iso = " << nb_iso << endl;
	}



	if (f_v) {
		cout << "surface_classify_wedge::sweep_Cayley done" << endl;
	}
}



void surface_classify_wedge::sweep_Sylvester(
		long int *Plane5_ranks, int nb_types,
		long int *plane_ago,
		std::string &options,
		int verbose_level)
// Plane5_ranks[nb_types * 5]
{
	int f_v = (verbose_level >= 1);
	int f_vv = (verbose_level >= 3);

	if (f_v) {
		cout << "surface_classify_wedge::sweep_Sylvester" << endl;
	}

	if (f_v) {
		cout << "surface_classify_wedge::sweep_Sylvester action = " << A->label << endl;
		cout << "surface_classify_wedge::sweep_Sylvester elt_size_in_int = " << A->elt_size_in_int << endl;
		cout << "surface_classify_wedge::sweep_Sylvester make_element_size = " << A->make_element_size << endl;
	}


	int f_break_early = false;
	int f_affine = false;


	std::map<std::string, std::string> symbol_table;

	miscellaneous::data_structures::string_tools ST;


	if (options.length()) {

		ST.parse_value_pairs(symbol_table,
				options, verbose_level - 1);

		if (f_v) {
			cout << "surface_classify_wedge::sweep_Sylvester parsing option pairs" << endl;
		}



		{
			std::map<std::string, std::string>::iterator it = symbol_table.begin();


			// Iterate through the map and print the elements
			while (it != symbol_table.end()) {
				string label;
				string val;

				label = it->first;
				val = it->second;
				if (f_v) {
					cout << "surface_classify_wedge::sweep_Sylvester "
							"key = " << label << " value = " << val << endl;
				}
				//std::cout << "Key: " << it->first << ", Value: " << it->second << std::endl;
				//assignment.insert(std::make_pair(label, a));
				if (label == "break_early" /*ST.stringcmp(label, "dense") == 0*/) {
					if (val == "on" /*ST.stringcmp(val, "on") == 0*/) {
						f_break_early = true;
						if (f_v) {
							cout << "surface_classify_wedge::sweep_Sylvester f_break_early = true" << endl;
						}
					}
					else if (val == "off" /*ST.stringcmp(val, "on") == 0*/) {
						f_break_early = false;
						if (f_v) {
							cout << "surface_classify_wedge::sweep_Sylvester f_break_early = false" << endl;
						}
					}
					else {
						cout << "surface_classify_wedge::sweep_Sylvester unknown value of option "
								<< label << " value " << val << " expected: 'on' or 'off'" << endl;
						exit(1);
					}
					if (f_v) {
						cout << "surface_classify_wedge::sweep_Sylvester break_early = " << f_break_early << endl;
					}
				}
				else if (label == "affine" /*ST.stringcmp(label, "dense") == 0*/) {
					if (val == "on" /*ST.stringcmp(val, "on") == 0*/) {
						f_affine = true;
						if (f_v) {
							cout << "surface_classify_wedge::sweep_Sylvester f_affine = true" << endl;
						}
					}
					else if (val == "off" /*ST.stringcmp(val, "on") == 0*/) {
						f_affine = false;
						if (f_v) {
							cout << "surface_classify_wedge::sweep_Sylvester f_affine = false" << endl;
						}
					}
					else {
						cout << "surface_classify_wedge::sweep_Sylvester unknown value of option "
								<< label << " value " << val << " expected: 'on' or 'off'" << endl;
						exit(1);
					}
					if (f_v) {
						cout << "surface_classify_wedge::sweep_Sylvester f_affine = " << f_affine << endl;
					}
				}
				else {
					cout << "surface_classify_wedge::sweep_Sylvester unrecognized option "
							<< label << " with value " << val << endl;
					exit(1);
				}
				++it;
			}
		}
	}




	if (f_v) {
		cout << "surface_classify_wedge::sweep_Sylvester f_break_early = " << f_break_early << endl;
		cout << "surface_classify_wedge::sweep_Sylvester f_affine = " << f_affine << endl;
	}






	int isomorphic_to;
	int *Elt_isomorphism;
	int *Elt_isomorphism_data;

	Elt_isomorphism = NEW_int(A->elt_size_in_int);
	Elt_isomorphism_data = NEW_int(A->make_element_size);


	int nb_iso;

	combinatorics::knowledge_base::knowledge_base K;

	nb_iso = K.cubic_surface_nb_reps(q);


	geometry::other_geometry::geometry_global Gg;


	int theta4 = Gg.nb_PG_elements(4, F->q);

	int t, h, lc_idx;
	int plane_coeffs[20];
	int linear_comb_coeffs[5];


	string *Table;
	string *Table2;
	string *Table_reverse;

	int max_nb_rows1 = nb_types * theta4;
	int max_nb_rows2 = nb_iso;
	int nb_cols1 = 8;
	int nb_cols2 = 14;
	int nb_cols3 = 8;

	int cnt = 0;
	int cnt2 = 0;
	int nb_identified = 0;


	Table = new string [max_nb_rows1 * nb_cols1];
	Table2 = new string [max_nb_rows1 * nb_cols2];
	Table_reverse = new string [max_nb_rows2 * nb_cols3];

	int Mtx[16];
	int N;


	for (t = 0; t < nb_types; t++) {

		for (h = 0; h < 5; h++) {
			PA->P->Subspaces->Grass_planes->unrank_lint_here_and_compute_perp(
					Mtx,
					Plane5_ranks[t * 5 + h],
					0 /* verbose_level */);
			Int_vec_copy(Mtx + 3 * 4, plane_coeffs + h * 4, 4);
		}

		if (f_v) {
			cout << "surface_classify_wedge::sweep_Sylvester "
					"type " << t << " plane ranks : ";
			Lint_vec_print(cout, Plane5_ranks + t * 5, 5);
			cout << " : plane coeffs: ";
			Int_vec_print(cout, plane_coeffs, 20);
			cout << endl;
		}

		//theta4 = 0;


		string s_plane_coeffs;

		int i;

		for (i = 0; i < 20; i++) {
			s_plane_coeffs += std::to_string(plane_coeffs[i]);
			if (i < 20 - 1) {
				s_plane_coeffs += ",";
			}
		}


		if (f_affine) {
			N = Gg.nb_AG_elements(5, F->q);
		}
		else {
			N = theta4;
		}

		if (f_v) {
			cout << "surface_classify_wedge::sweep_Sylvester "
					"N = " << N << endl;
		}

		for (lc_idx = 0; lc_idx < N; lc_idx++) {

			if (f_affine) {
				Gg.AG_element_unrank(F->q, linear_comb_coeffs, 1, 5, lc_idx);

			}
			else {
				F->Projective_space_basic->PG_element_unrank_modified(
						linear_comb_coeffs, 1, 5, lc_idx);
			}

			if ((lc_idx % 1000) == 0) {
				cout << "surface_classify_wedge::sweep_Sylvester "
						"cnt=" << cnt << " type " << t
						<< " lc_idx = " << lc_idx << " / " << N << endl;
			}


			string s_lc_coeffs;

			int j;

			for (j = 0; j < 5; j++) {
				s_lc_coeffs += std::to_string(linear_comb_coeffs[j]);
				if (j < 4) {
					s_lc_coeffs += ",";
				}
			}

			cubic_surfaces_in_general::surface_create_description Descr;
			cubic_surfaces_in_general::surface_create *SC;

			SC = NEW_OBJECT(cubic_surfaces_in_general::surface_create);

			Descr.f_Pentahedral_form = true;
			Descr.Pentahedral_form_params25_text = s_plane_coeffs + "," + s_lc_coeffs;


			Descr.f_space_pointer = true;
			Descr.space_pointer = PA;

			if (f_vv) {
				cout << "surface_classify_wedge::sweep_Sylvester "
						"type " << t << " lc_idx = " << lc_idx << " / " << N << endl;
			}
			if (false) {
				cout << "surface_classify_wedge::sweep_Sylvester before SC->init" << endl;
			}
			SC->init(
					&Descr, verbose_level - 3);

			if (false) {
				cout << "surface_classify_wedge::sweep_Sylvester after SC->init" << endl;
			}
			if (f_vv) {
				cout << "surface_classify_wedge::sweep_Sylvester "
						"type " << t << " lc_idx = " << lc_idx << " / " << N
						<< " nb_lines=" << SC->SO->Variety_object->Line_sets->Set_size[0] << endl;
			}

			if (SC->SO->Variety_object->Line_sets->Set_size[0] == 27) {

				if (f_vv) {
					cout << "surface_classify_wedge::sweep_Sylvester "
							"cnt=" << cnt << " type " << t
							<< " lc_idx = " << lc_idx << " / " << N << " has 27 lines" << endl;
				}
				identify_surface(
					SC->SO->Variety_object->eqn,
					isomorphic_to, Elt_isomorphism,
					verbose_level - 3);

				if (f_v) {
					cout << "surface_classify_wedge::sweep_Sylvester surface " << SC->SO->label_txt
							<< " belongs to iso type " << isomorphic_to << endl;
				}

				if (false) {
					cout << "surface_classify_wedge::sweep_Sylvester "
							" Elt_isomorphism = " << endl;
					A->Group_element->print_quick(cout, Elt_isomorphism);
				}

				if (false) {
					cout << "surface_classify_wedge::sweep_Sylvester "
							"before code_for_make_element" << endl;
				}
				A->Group_element->code_for_make_element(
						Elt_isomorphism_data, Elt_isomorphism);
				if (false) {
					cout << "surface_classify_wedge::sweep_Sylvester "
							"after code_for_make_element" << endl;
				}

				string s_transform;


				s_transform = Int_vec_stringify(Elt_isomorphism_data, A->make_element_size);


				Table[cnt * nb_cols1 + 0] = std::to_string(cnt);
				Table[cnt * nb_cols1 + 1] = std::to_string(t);
				Table[cnt * nb_cols1 + 2] = std::to_string(plane_ago[t]);
				Table[cnt * nb_cols1 + 3] = std::to_string(lc_idx);
				Table[cnt * nb_cols1 + 4] = "\"" + s_plane_coeffs + "\"";
				Table[cnt * nb_cols1 + 5] = "\"" + s_lc_coeffs + "\"";
				Table[cnt * nb_cols1 + 6] = std::to_string(isomorphic_to);
				Table[cnt * nb_cols1 + 7] = "\"" + s_transform + "\"";




				if (Table_reverse[isomorphic_to * nb_cols3 + 0].length() == 0) {
					Table_reverse[isomorphic_to * nb_cols3 + 0] = std::to_string(isomorphic_to);
					Table_reverse[isomorphic_to * nb_cols3 + 1] = std::to_string(cnt);
					Table_reverse[isomorphic_to * nb_cols3 + 2] = std::to_string(t);
					Table_reverse[isomorphic_to * nb_cols3 + 3] = std::to_string(plane_ago[t]);
					Table_reverse[isomorphic_to * nb_cols3 + 4] = std::to_string(lc_idx);
					Table_reverse[isomorphic_to * nb_cols3 + 5] = "\"" + s_plane_coeffs + "\"";
					Table_reverse[isomorphic_to * nb_cols3 + 6] = "\"" + s_lc_coeffs + "\"";
					Table_reverse[isomorphic_to * nb_cols3 + 7] = "\"" + s_transform + "\"";
					nb_identified++;
				}

				cnt++;

			}
			else {
				// less than 27 lines, no isomorphism testing

				if (Int_vec_is_zero(SC->SO->Variety_object->eqn, Surf->PolynomialDomains->Poly3_4->get_nb_monomials())) {

				}
				else {
					string s_eqn;

					s_eqn = Int_vec_stringify(SC->SO->Variety_object->eqn, Surf->PolynomialDomains->Poly3_4->get_nb_monomials());

					int nb_points, nb_lines;

					string s_points;
					string s_lines;

					nb_points = SC->SO->Variety_object->Point_sets->Set_size[0];
					nb_lines = SC->SO->Variety_object->Line_sets->Set_size[0];

					s_points = Lint_vec_stringify(SC->SO->Variety_object->Point_sets->Sets[0], nb_points);
					s_lines = Lint_vec_stringify(SC->SO->Variety_object->Line_sets->Sets[0], nb_lines);

					if (f_vv) {
						cout << "surface_classify_wedge::sweep_Sylvester "
								"cnt=" << cnt << " type " << t
								<< " lc_idx = " << lc_idx << " / " << N << " does not have 27 lines, computing singular points" << endl;
					}
					SC->SO->Variety_object->compute_singular_points(
								verbose_level - 2);


					string s_singular_pts;
					int nb_singular_pts = 0;

					if (SC->SO->Variety_object->f_has_singular_points) {
						nb_singular_pts = SC->SO->Variety_object->Singular_points.size();
						s_singular_pts = Lint_vec_stl_stringify(SC->SO->Variety_object->Singular_points);
					}

					if (f_vv) {
						cout << "surface_classify_wedge::sweep_Sylvester "
								"cnt=" << cnt << " type " << t
								<< " lc_idx = " << lc_idx << " / " << N
								<< " does not have 27 lines, nb_singular_pts = " << nb_singular_pts << endl;
					}

					Table2[cnt2 * nb_cols2 + 0] = std::to_string(cnt);
					Table2[cnt2 * nb_cols2 + 1] = std::to_string(t);
					Table2[cnt2 * nb_cols2 + 2] = std::to_string(plane_ago[t]);
					Table2[cnt2 * nb_cols2 + 3] = std::to_string(lc_idx);
					Table2[cnt2 * nb_cols2 + 4] = "\"" + s_plane_coeffs + "\"";
					Table2[cnt2 * nb_cols2 + 5] = "\"" + s_lc_coeffs + "\"";
					Table2[cnt2 * nb_cols2 + 6] = "\"" + s_eqn + "\"";
					Table2[cnt2 * nb_cols2 + 7] = std::to_string(nb_points);
					Table2[cnt2 * nb_cols2 + 8] = std::to_string(nb_lines);
					Table2[cnt2 * nb_cols2 + 9] = "\"" + s_points + "\"";
					Table2[cnt2 * nb_cols2 + 10] = "\"" + s_lines + "\"";
					Table2[cnt2 * nb_cols2 + 11] = std::to_string(SC->SO->Variety_object->f_has_singular_points);
					Table2[cnt2 * nb_cols2 + 12] = std::to_string(nb_singular_pts);
					Table2[cnt2 * nb_cols2 + 13] = "\"" + s_singular_pts + "\"";


					cnt2++;
				}

			}



			FREE_OBJECT(SC);

			if (f_break_early && nb_identified == nb_iso) {
				break;
			}

		}
	} // next t

	int nb_rows1, nb_rows2, nb_rows3;

	nb_rows1 = cnt;
	nb_rows2 = cnt2;
	nb_rows3 = max_nb_rows2;

	string fname;

	fname = "Sylvester_q" + std::to_string(q) + ".csv";

	miscellaneous::orbiter_kernel_system::file_io Fio;

	std::string headings1;


	headings1 = "Cnt,PlaneIso,PlaneAgo,Idx,Plane20,Lc5,IsoIdx,Transform";


	Fio.Csv_file_support->write_table_of_strings(
			fname,
			nb_rows1, nb_cols1, Table,
			headings1,
			verbose_level);



	std::string headings2;


	headings2 = "Cnt,PlaneIso,PlaneAgo,Idx,Plane20,Lc5,Eqn20,NbPts,Nb_lines,Pts,Lines,FHasSingPts,NbSingPts,SingPts";

	fname = "Sylvester_q" + std::to_string(q) + "_not27.csv";




	Fio.Csv_file_support->write_table_of_strings(
			fname,
			nb_rows2, nb_cols2, Table2,
			headings2,
			verbose_level);





	fname = "Sylvester_reverse_q" + std::to_string(q) + ".csv";



	std::string headings3;


	headings3 = "IsoIdx,Cnt,PlaneIso,PlaneAgo,Idx,Plane20,Lc5,Transform";


	Fio.Csv_file_support->write_table_of_strings(
			fname,
			nb_rows1, nb_cols1, Table_reverse,
			headings2,
			verbose_level);



	int iso_idx;

	for (iso_idx = 0; iso_idx < nb_iso; iso_idx++) {

		fname = "Sylvester_reverse_q" + std::to_string(q) + "_iso" + std::to_string(iso_idx) + ".csv";


		std::string *Table3;

		Table3 = new std::string[nb_rows1 * nb_cols1];

		int nb_rows3;
		int i, j;

		nb_rows3 = 0;

		for (i = 0; i < nb_rows1; i++) {

			if (Table[i * nb_cols1 + 6] == std::to_string(iso_idx)) {
				for (j = 0; j < nb_cols1; j++) {
					Table3[nb_rows3 * nb_cols1 + j] = Table[i * nb_cols1 + j];
				}
				nb_rows3++;
			}
		}
		std::string headings3;


		headings3 = "Cnt,PlaneIso,PlaneAgo,Idx,Plane20,Lc5,IsoIdx,Transform";


		Fio.Csv_file_support->write_table_of_strings(
				fname,
				nb_rows3, nb_cols1, Table3,
				headings3,
				verbose_level);

		delete [] Table3;

	}



	delete [] Table;
	delete [] Table2;
	delete [] Table_reverse;

	FREE_int(Elt_isomorphism);
	FREE_int(Elt_isomorphism_data);

	if (f_v) {
		cout << "surface_classify_wedge::sweep_Sylvester "
				"nb_identified = " << nb_identified << " nb_iso = " << nb_iso << endl;
		cout << "surface_classify_wedge::sweep_Sylvester "
				"cnt2 = " << cnt2 << endl;
	}




	if (f_v) {
		cout << "surface_classify_wedge::sweep_Sylvester done" << endl;
	}
}


void surface_classify_wedge::Sylvester_pentahedral_form_after_sweep(
		std::string &surface_label,
		long int *Plane5_ranks, int nb_types,
		long int *&Pentahedron5_ranks,
		int *&Pentahedron5_coeffs,
		int *&linear_combination5,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "surface_classify_wedge::Sylvester_pentahedral_form_after_sweep" << endl;
	}

	applications_in_algebraic_geometry::cubic_surfaces_in_general::surface_create *SC;

	SC = Get_object_of_cubic_surface(surface_label);


	if (!PA->f_has_action_on_planes) {
		cout << "surface_classify_wedge::Sylvester_pentahedral_form_after_sweep "
				"the action on planes is not available" << endl;
		exit(1);
	}



	int isomorphic_to;
	int *Elt_iso1;
	int *Elt_iso1v;
	int *Elt_iso2;
	int *Elt_iso3;

	Elt_iso1 = NEW_int(A->elt_size_in_int);
	Elt_iso1v = NEW_int(A->elt_size_in_int);
	Elt_iso2 = NEW_int(A->elt_size_in_int);
	Elt_iso3 = NEW_int(A->elt_size_in_int);
	if (f_v) {
		cout << "surface_classify_wedge::Sylvester_pentahedral_form_after_sweep "
				"before identify_surface" << endl;
	}
	identify_surface(
		SC->SO->Variety_object->eqn,
		isomorphic_to, Elt_iso1,
		verbose_level);
	if (f_v) {
		cout << "surface_classify_wedge::Sylvester_pentahedral_form_after_sweep "
				"after identify_surface" << endl;
	}
	if (f_v) {
		cout << "surface_classify_wedge::Sylvester_pentahedral_form_after_sweep "
				"surface belongs to iso type "
				<< isomorphic_to << endl;
	}

	if (f_v) {
		cout << "surface_classify_wedge::Sylvester_pentahedral_form_after_sweep "
				" Elt_iso1 = " << endl;
		A->Group_element->print_quick(cout, Elt_iso1);
	}

	int nb_iso;

	combinatorics::knowledge_base::knowledge_base K;

	nb_iso = K.cubic_surface_nb_reps(q);

	string fname;

	//fname = "Sylvester_q" + std::to_string(q) + ".csv";
	fname = "Sylvester_reverse_q" + std::to_string(q) + ".csv";

	miscellaneous::orbiter_kernel_system::file_io Fio;
	std::string *col_labels;
	std::string *Table_reverse;
	int m, nb_cols2;

	if (f_v) {
		cout << "surface_classify_wedge::Sylvester_pentahedral_form_after_sweep "
				"before read_table_of_strings_and_drop_quotes" << endl;
	}
	Fio.Csv_file_support->read_table_of_strings_and_drop_quotes(
			fname, col_labels,
			Table_reverse, m, nb_cols2,
			verbose_level - 1);
	if (f_v) {
		cout << "surface_classify_wedge::Sylvester_pentahedral_form_after_sweep "
				"after read_table_of_strings_and_drop_quotes" << endl;
		cout << "surface_classify_wedge::Sylvester_pentahedral_form_after_sweep "
				"table size = " << m << " x " << nb_cols2 << endl;
	}
	if (m != nb_iso) {
		cout << "surface_classify_wedge::Sylvester_pentahedral_form_after_sweep "
				"m != nb_iso" << endl;
		exit(1);
	}
#if 0
	Table_reverse[isomorphic_to * nb_cols2 + 0] = std::to_string(isomorphic_to);
	Table_reverse[isomorphic_to * nb_cols2 + 1] = std::to_string(cnt);
	Table_reverse[isomorphic_to * nb_cols2 + 2] = std::to_string(t);
	Table_reverse[isomorphic_to * nb_cols2 + 3] = std::to_string(lc_idx);
	Table_reverse[isomorphic_to * nb_cols2 + 4] = "\"" + s_plane_coeffs + "\"";
	Table_reverse[isomorphic_to * nb_cols2 + 5] = "\"" + s_lc_coeffs + "\"";
	Table_reverse[isomorphic_to * nb_cols2 + 6] = "\"" + s_transform + "\"";
#endif

	int t, lc_idx;
	int *transform_data;
	int sz;

	t = std::stoi(Table_reverse[isomorphic_to * nb_cols2 + 2]);
	lc_idx = std::stoi(Table_reverse[isomorphic_to * nb_cols2 + 4]);
	Int_vec_scan(Table_reverse[isomorphic_to * nb_cols2 + 7], transform_data, sz);


	A->Group_element->make_element(
			Elt_iso2, transform_data, verbose_level - 2);

	if (f_v) {
		cout << "surface_classify_wedge::Sylvester_pentahedral_form_after_sweep "
				" Elt_iso2 = " << endl;
		A->Group_element->print_quick(cout, Elt_iso2);
	}

	// Elt_iso3 goes from the 5 planes from the classification
	// and maps them to the 5 planes in the given surface.

	A->Group_element->element_invert(Elt_iso1, Elt_iso1v, 0 /* verbose_level */);
	A->Group_element->element_mult(Elt_iso2, Elt_iso1v, Elt_iso3, 0 /* verbose_level */);

	if (f_v) {
		cout << "surface_classify_wedge::Sylvester_pentahedral_form_after_sweep "
				" Elt_iso3 = " << endl;
		A->Group_element->print_quick(cout, Elt_iso3);
	}



	Pentahedron5_ranks = NEW_lint(5);

	int i;

	if (f_v) {
		cout << "surface_classify_wedge::Sylvester_pentahedral_form_after_sweep "
				" Pentahedron5_ranks = " << endl;
		Lint_vec_print(cout, Plane5_ranks, 5);
		cout << endl;
	}
	for (i = 0; i < 5; i++) {
		long int a, b;

		a = Plane5_ranks[t * 5 + i];
		b = PA->A_on_planes->Group_element->element_image_of(a, Elt_iso3, 0 /*verbose_level*/);
		Pentahedron5_ranks[i] = b;
	}
	if (f_v) {
		cout << "surface_classify_wedge::Sylvester_pentahedral_form_after_sweep "
				" Pentahedron5_ranks in coordinates = " << endl;
		Lint_vec_print(cout, Pentahedron5_ranks, 5);
		cout << endl;
	}

	int Mtx[16];
	//int Pentahedron5_coeffs[20];


	Pentahedron5_coeffs = NEW_int(20);

	int h;


	for (h = 0; h < 5; h++) {
		PA->P->Subspaces->Grass_planes->unrank_lint_here_and_compute_perp(
				Mtx,
				Pentahedron5_ranks[h],
				0 /* verbose_level */);
		Int_vec_copy(Mtx + 3 * 4, Pentahedron5_coeffs + h * 4, 4);
		F->Projective_space_basic->PG_element_normalize(
				Pentahedron5_coeffs + h * 4, 1, 4,
				0 /* verbose_level */);
	}

	if (f_v) {
		cout << "surface_classify_wedge::Sylvester_pentahedral_form_after_sweep "
				"Pentahedron plane ranks : ";
		Lint_vec_print(cout, Pentahedron5_ranks, 5);
		cout << endl;
		cout << "surface_classify_wedge::Sylvester_pentahedral_form_after_sweep "
				"plane coeffs: " << endl;
		Int_matrix_print(Pentahedron5_coeffs, 5, 4);
	}

	int *System;
	int param25[25];
	int coeffs20[20];
	int a;

	System = NEW_int(20 * 6);


	for (h = 0; h < 5; h++) {

		Int_vec_zero(param25, 25);
		Int_vec_copy(Pentahedron5_coeffs, param25, 20);
		param25[20 + h] = 1;
		if (f_v) {
			cout << "surface_classify_wedge::Sylvester_pentahedral_form_after_sweep "
					"before Surf->create_equation_Pentahedral_form" << endl;
		}
		Surf->create_equation_Pentahedral_form(
				param25, coeffs20,
				verbose_level - 2);
		if (f_v) {
			cout << "surface_classify_wedge::Sylvester_pentahedral_form_after_sweep "
					"after Surf->create_equation_Pentahedral_form" << endl;
		}
		if (f_v) {
			cout << "surface_classify_wedge::Sylvester_pentahedral_form_after_sweep "
					"coeffs20 = ";
			Int_vec_print(cout, coeffs20, 20);
			cout << endl;
		}


		for (i = 0; i < 20; i++) {
			a = coeffs20[i];
			System[i * 6 + h] = a;
		}
	}
	for (i = 0; i < 20; i++) {
		a = SC->SO->Variety_object->eqn[i];
		System[i * 6 + 5] = F->negate(a);
	}
	if (f_v) {
		cout << "surface_classify_wedge::Sylvester_pentahedral_form_after_sweep System: " << endl;
		Int_matrix_print(System, 20, 6);
	}


	int nb_base_cols;

	nb_base_cols = F->Linear_algebra->RREF_and_kernel(
			6 /*n*/, 20 /* k */,
			System, verbose_level - 3);

	if (f_v) {
		cout << "surface_classify_wedge::Sylvester_pentahedral_form_after_sweep "
				"nb_base_cols = " << nb_base_cols << endl;
	}

	if (nb_base_cols != 5) {
		cout << "surface_classify_wedge::Sylvester_pentahedral_form_after_sweep "
				"nb_base_cols is not equal to 5" << endl;
		exit(1);
	}

	if (f_v) {
		cout << "surface_classify_wedge::Sylvester_pentahedral_form_after_sweep "
				"System: " << endl;
		Int_matrix_print(System, 6, 6);
	}

	F->Projective_space_basic->PG_element_normalize(
			System + 5 * 6, 1, 6,
			0 /* verbose_level */);

	if (f_v) {
		cout << "surface_classify_wedge::Sylvester_pentahedral_form_after_sweep "
				"System after right normalization " << endl;
		Int_matrix_print(System, 6, 6);
	}

	linear_combination5 = NEW_int(5);
	Int_vec_copy(System + 5 * 6, linear_combination5, 5);

	FREE_int(System);

	FREE_int(transform_data);
	delete [] Table_reverse;
	FREE_int(Elt_iso1);
	FREE_int(Elt_iso1v);
	FREE_int(Elt_iso2);
	FREE_int(Elt_iso3);

	if (f_v) {
		cout << "surface_classify_wedge::Sylvester_pentahedral_form_after_sweep done" << endl;
	}
}


void surface_classify_wedge::identify_general_abcd_and_print_table(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int a, b, c, d;
	int q4, q3, q2;

	if (f_v) {
		cout << "surface_classify_wedge::identify_general_abcd_and_print_table" << endl;
	}

	q2 = q * q;
	q3 = q2 * q;
	q4 = q3 * q;

	int *Iso_type;
	int *Nb_lines;
	//int *Nb_E;

	Iso_type = NEW_int(q4);
	Nb_lines = NEW_int(q4);
	//Nb_E = NEW_int(q4);

	for (a = 0; a < q4; a++) {
		Iso_type[a] = -1;
		Nb_lines[a] = -1;
		//Nb_E[a] = -1;
	}

	if (f_v) {
		cout << "surface_classify_wedge::identify_general_abcd_and_print_table "
				"before identify_general_abcd" << endl;
	}
	identify_general_abcd(Iso_type, Nb_lines, verbose_level);
	if (f_v) {
		cout << "surface_classify_wedge::identify_general_abcd_and_print_table "
				"after identify_general_abcd" << endl;
	}


	cout << "(a,b,c,d); \\# lines & \\mbox{OCN} \\\\" << endl;
	for (a = 1; a < q; a++) {
		for (b = 1; b < q; b++) {
			for (c = 1; c < q; c++) {
				for (d = 1; d < q; d++) {
					cout << "$(" << a << "," << b << "," << c << "," << d << ")$; ";
#if 0
					cout << "$(";
						F->print_element(cout, a);
						cout << ", ";
						F->print_element(cout, b);
						cout << ", ";
						F->print_element(cout, c);
						cout << ", ";
						F->print_element(cout, d);
						cout << ")$; ";
#endif
					cout << Nb_lines[a * q3 + b * q2 + c * q + d] << "; ";
					//cout << Nb_E[a * q3 + b * q2 + c * q + d] << "; ";
					cout << Iso_type[a * q3 + b * q2 + c * q + d];
					cout << "\\\\" << endl;
				}
			}
		}
	}

	string *Table;
	int h = 0;
	int nb_lines, iso, nb_e;
	combinatorics::knowledge_base::knowledge_base K;
	miscellaneous::orbiter_kernel_system::file_io Fio;


	int nb_rows, nb_cols;

	nb_rows = q4;
	nb_cols = 4;

	Table = new std::string [nb_rows * nb_cols];

	for (a = 1; a < q; a++) {
		for (b = 1; b < q; b++) {
			for (c = 1; c < q; c++) {
				for (d = 1; d < q; d++) {
					nb_lines = Nb_lines[a * q3 + b * q2 + c * q + d];
					iso = Iso_type[a * q3 + b * q2 + c * q + d];

					if (iso == -1) {
						continue;
					}

					if (iso >= 0) {
						nb_e = K.cubic_surface_nb_Eckardt_points(q, iso);
					}
					else {
						nb_e = -1;
					}

					int abcd[4];

					abcd[0] = a;
					abcd[1] = b;
					abcd[2] = c;
					abcd[3] = d;

					Table[h * 7 + 0] = "\"" + Int_vec_stringify(abcd, 4) + "\"";
					Table[h * 7 + 1] = std::to_string(nb_lines);
					Table[h * 7 + 2] = std::to_string(iso);
					Table[h * 7 + 3] = std::to_string(nb_e);
					h++;
				}
			}
		}
	}

	nb_rows = h;

	std::string *Col_headings;

	Col_headings = new string[4];
	Col_headings[0] = "abcd";
	Col_headings[1] = "NB_LINES";
	Col_headings[2] = "OCN";
	Col_headings[3] = "NB_E";

	string fname;

	fname = "surface_recognize_abcd_q" + std::to_string(q) + ".csv";


	Fio.Csv_file_support->write_table_of_strings_with_col_headings(
			fname,
			nb_rows, nb_cols, Table,
			Col_headings,
			verbose_level);


	cout << "Written file " << fname << " of size " << Fio.file_size(fname) << endl;


	delete [] Col_headings;
	delete [] Table;

	FREE_int(Iso_type);
	FREE_int(Nb_lines);

	if (f_v) {
		cout << "surface_classify_wedge::identify_general_abcd_and_print_table done" << endl;
	}
}


void surface_classify_wedge::identify_general_abcd(
	int *Iso_type, int *Nb_lines,
	int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i, a, b, c, d;
	int a0, b0;
	int iso_type;
	int *Elt;
	int q2, q3, q4;
	geometry::other_geometry::geometry_global Geo;

	if (f_v) {
		cout << "surface_classify_wedge::identify_general_abcd" << endl;
	}


	q2 = q * q;
	q3 = q2 * q;
	q4 = q3 * q;

	Elt = NEW_int(A->elt_size_in_int);
	if (f_v) {
		cout << "surface_classify_wedge::identify_general_abcd "
			"looping over all a:" << endl;
	}

	for (i = 0; i < q4; i++) {
		Iso_type[i] = -1;
		Nb_lines[i] = -1;
		//Nb_E[i] = -1;
	}

	for (a = 1; a < q; a++) {

		if (f_v) {
			cout << "surface_classify_wedge::identify_general_abcd "
				"a = " << a << endl;
		}

		if (a == 0 || a == 1) {
			continue;
		}

		for (b = 1; b < q; b++) {

			if (f_v) {
				cout << "surface_classify_wedge::identify_general_abcd "
					" b = " << b << endl;
			}

			if (b == 0 || b == 1) {
				continue;
			}

			if (b == a) {
				continue;
			}

			if (EVEN(q)) {

				Geo.minimal_orbit_rep_under_stabilizer_of_frame_characteristic_two(
						F, a, b,
						a0, b0, verbose_level);

				if (f_v) {
					cout << "a=" << a << " b=" << b << " a0=" << a0 << " b0=" << b0 << endl;
				}

				if (a0 < a) {
					if (f_v) {
						cout << "skipping" << endl;
					}
					continue;
				}
				if (a0 == a && b0 < b) {
					if (f_v) {
						cout << "skipping" << endl;
					}
					continue;
				}
			}

			for (c = 1; c < q; c++) {
				if (f_v) {
					cout << "surface_classify_wedge::identify_general_abcd "
						"a = " << a << " b = " << b << " c = " << c << endl;
				}


				if (c == 0 || c == 1) {
					continue;
				}

				if (c == a) {
					continue;
				}



				for (d = 1; d < q; d++) {

					if (d == 0 || d == 1) {
						continue;
					}

					if (d == b) {
						continue;
					}

					if (d == c) {
						continue;
					}

#if 0
					// ToDo
					// warning: special case

					if (d != a) {
						continue;
					}
#endif

					if (f_v) {
						cout << "surface_classify_wedge::identify_general_abcd "
							"a = " << a << " b = " << b << " c = " << c << " d = " << d << endl;
					}

					int m1;


					m1 = F->negate(1);


#if 0
					// this is a test for having 6 Eckardt points:
					int b2, b2v, x1, x2;

					b2 = F->mult(b, b);
					//cout << "b2=" << b2 << endl;
					b2v = F->inverse(b2);
					//cout << "b2v=" << b2v << endl;

					x1 = F->add(F->mult(2, b), m1);
					x2 = F->mult(x1, b2v);

					if (c != x2) {
						cout << "skipping" << endl;
						continue;
					}
#endif



#if 0
					F->minimal_orbit_rep_under_stabilizer_of_frame(c, d,
							c0, d0, verbose_level);

					cout << "c=" << c << " d=" << d << " c0=" << c0 << " d0=" << d0 << endl;


					if (c0 < c) {
						cout << "skipping" << endl;
						continue;
					}
					if (c0 == c && d0 < d) {
						cout << "skipping" << endl;
						continue;
					}
#endif


					if (f_v) {
						cout << "nonconical test" << endl;
					}

					int admbc;
					//int m1;
					int a1, b1, c1, d1;
					int a1d1, b1c1;
					int ad, bc;
					int adb1c1, bca1d1;


					//m1 = F->negate(1);

					a1 = F->add(a, m1);
					b1 = F->add(b, m1);
					c1 = F->add(c, m1);
					d1 = F->add(d, m1);

					ad = F->mult(a, d);
					bc = F->mult(b, c);

					adb1c1 = F->mult3(ad, b1, c1);
					bca1d1 = F->mult3(bc, a1, d1);

					a1d1 = F->mult(a1, d1);
					b1c1 = F->mult(b1, c1);
					if (a1d1 == b1c1) {
						continue;
					}
					if (adb1c1 == bca1d1) {
						continue;
					}



					admbc = F->add(F->mult(a, d), F->negate(F->mult(b, c)));

					if (admbc == 0) {
						continue;
					}

					Iso_type[a * q3 + b * q2 + c * q + d] = -2;
					Nb_lines[a * q3 + b * q2 + c * q + d] = -1;
					//Nb_E[a * q3 + b * q2 + c * q + d] = -1;

					geometry::algebraic_geometry::surface_object *SO;

					SO = Surf->create_surface_general_abcd(
							a, b, c, d,
							verbose_level);


					identify_surface(
							SO->Variety_object->eqn,
							iso_type, Elt,
							verbose_level);

					if (f_v) {
						cout << "surface_classify_wedge::identify_general_abcd "
								"a = " << a << " b = " << b << " c = " << c << " d = " << d
								<< " is isomorphic to iso_type "
							<< iso_type << ", an isomorphism is:" << endl;
						A->Group_element->element_print_quick(Elt, cout);
					}

					Iso_type[a * q3 + b * q2 + c * q + d] = iso_type;
					Nb_lines[a * q3 + b * q2 + c * q + d] = SO->Variety_object->Line_sets->Set_size[0];
					//Nb_E[a * q3 + b * q2 + c * q + d] = nb_E;
				}
			}
		}
	}

	FREE_int(Elt);
	if (f_v) {
		cout << "surface_classify_wedge::identify_general_abcd done" << endl;
	}
}


void surface_classify_wedge::identify_Eckardt_and_print_table(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i;
	//int m;

	if (f_v) {
		cout << "surface_classify_wedge::identify_Eckardt_and_print_table" << endl;
	}

	int *Iso_type;
	int *Nb_lines;
	//int *Nb_E;

	Iso_type = NEW_int(q);
	Nb_lines = NEW_int(q);
	//Nb_E = NEW_int(q);
	for (i = 0; i < q; i++) {
		Iso_type[i] = -1;
		//Nb_E[i] = -1;
	}
	identify_Eckardt(Iso_type, Nb_lines, verbose_level);

#if 0
	m = q - 3;
	cout << "\\begin{array}{c|*{" << m << "}{c}}" << endl;
	for (i = 0; i < m; i++) {
		cout << " & " << i + 2;
	}
	cout << "\\\\" << endl;
	cout << "\\hline" << endl;
	//cout << "\\# E ";
	for (i = 0; i < m; i++) {
		cout << " & ";
		if (Nb_E[i + 2] == -1) {
			cout << "\\times ";
		}
		else {
			cout << Nb_E[i + 2];
		}
	}
	cout << "\\\\" << endl;
	cout << "\\hline" << endl;
	cout << "\\mbox{Iso} ";
	for (i = 0; i < m; i++) {
		cout << " & ";
		if (Nb_E[i + 2] == -1) {
			cout << "\\times ";
		}
		else {
			cout << Iso_type[i + 2];
		}
	}
	cout << "\\\\" << endl;
	cout << "\\hline" << endl;
	cout << "\\end{array}" << endl;
#endif

	FREE_int(Iso_type);
	FREE_int(Nb_lines);

	if (f_v) {
		cout << "surface_classify_wedge::identify_Eckardt_and_print_table done" << endl;
	}
}

void surface_classify_wedge::identify_F13_and_print_table(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int a;

	if (f_v) {
		cout << "surface_classify_wedge::identify_F13_and_print_table" << endl;
	}

	int *Iso_type;
	int *Nb_lines;
	//int *Nb_E;

	Iso_type = NEW_int(q);
	Nb_lines = NEW_int(q);
	//Nb_E = NEW_int(q);

	for (a = 0; a < q; a++) {
		Iso_type[a] = -1;
		Nb_lines[a] = -1;
		//Nb_E[a] = -1;
	}

	identify_F13(Iso_type, Nb_lines, verbose_level);


	cout << "\\begin{array}{|c|c|c|c|}" << endl;
	cout << "\\hline" << endl;
	cout << "a & a & \\# lines & \\mbox{OCN} \\\\" << endl;
	cout << "\\hline" << endl;
	for (a = 1; a < q; a++) {
		cout << a << " & ";
		F->Io->print_element(cout, a);
		cout << " & ";
		cout << Nb_lines[a] << " & ";
		//cout << Nb_E[a] << " & ";
		cout << Iso_type[a] << "\\\\" << endl;
	}
	cout << "\\hline" << endl;
	cout << "\\end{array}" << endl;

	FREE_int(Iso_type);
	FREE_int(Nb_lines);

	if (f_v) {
		cout << "surface_classify_wedge::identify_F13_and_print_table done" << endl;
	}
}

void surface_classify_wedge::identify_Bes_and_print_table(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int a, c;

	if (f_v) {
		cout << "surface_classify_wedge::identify_Bes_and_print_table" << endl;
	}

	int *Iso_type;
	int *Nb_lines;
	//int *Nb_E;

	Iso_type = NEW_int(q * q);
	Nb_lines = NEW_int(q * q);
	//Nb_E = NEW_int(q * q);

	for (a = 0; a < q * q; a++) {
		Iso_type[a] = -1;
		Nb_lines[a] = -1;
		//Nb_E[a] = -1;
	}

	identify_Bes(Iso_type, Nb_lines, verbose_level);


	//cout << "\\begin{array}{|c|c|c|}" << endl;
	//cout << "\\hline" << endl;
	cout << "(a,c); \\# lines & \\mbox{OCN} \\\\" << endl;
	//cout << "\\hline" << endl;
	for (a = 2; a < q; a++) {
		for (c = 2; c < q; c++) {
			cout << "(" << a << "," << c << "); (";
			F->Io->print_element(cout, a);
			cout << ", ";
			F->Io->print_element(cout, c);
			cout << "); ";
			cout << Nb_lines[a * q + c] << "; ";
			//cout << Nb_E[a * q + c] << "; ";
			cout << Iso_type[a * q + c];
			cout << "\\\\" << endl;
		}
	}
	//cout << "\\hline" << endl;
	//cout << "\\end{array}" << endl;


	FREE_int(Iso_type);
	FREE_int(Nb_lines);

	if (f_v) {
		cout << "surface_classify_wedge::identify_Bes_and_print_table done" << endl;
	}
}


void surface_classify_wedge::identify_Eckardt(
	int *Iso_type, int *Nb_lines, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int a, b, alpha, beta;
	int iso_type;
	int *Elt;

	if (f_v) {
		cout << "surface_classify_wedge::identify_Eckardt" << endl;
	}

	Elt = NEW_int(A->elt_size_in_int);
	cout << "surface_classify_wedge::identify_Eckardt "
			"looping over all a:" << endl;
	b = 1;
	for (a = 2; a < q - 1; a++) {
		if (f_v) {
			cout << "surface_classify_wedge::identify_Eckardt "
				"a = " << a << endl;
		}


		geometry::algebraic_geometry::surface_object *SO;

		SO = Surf->create_Eckardt_surface(
				a, b,
				alpha, beta,
				verbose_level);

		identify_surface(
				SO->Variety_object->eqn,
			iso_type, Elt,
			verbose_level);

		if (f_v) {
			cout << "surface_classify_wedge::identify_Eckardt "
				"a = " << a << " is isomorphic to iso_type "
				<< iso_type << ", an isomorphism is:" << endl;
			A->Group_element->element_print_quick(Elt, cout);
		}

		Iso_type[a] = iso_type;
		Nb_lines[a] = SO->Variety_object->Line_sets->Set_size[0];
		//Nb_E[a] = nb_E;

		FREE_OBJECT(SO);

	}

	FREE_int(Elt);
	if (f_v) {
		cout << "surface_classify_wedge::identify_Eckardt done" << endl;
	}
}

void surface_classify_wedge::identify_F13(
	int *Iso_type, int *Nb_lines, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int a;
	int iso_type;
	int *Elt;

	if (f_v) {
		cout << "surface_classify_wedge::identify_F13" << endl;
	}

	Elt = NEW_int(A->elt_size_in_int);
	cout << "surface_classify_wedge::identify_F13 "
			"looping over all a:" << endl;
	for (a = 1; a < q; a++) {
		if (f_v) {
			cout << "surface_classify_wedge::identify_F13 "
				"a = " << a << endl;
		}

		Iso_type[a] = -1;
		Nb_lines[a] = -1;
		//Nb_E[a] = -1;

		geometry::algebraic_geometry::surface_object *SO;

		SO = Surf->create_surface_F13(a, verbose_level);


		identify_surface(
				SO->Variety_object->eqn,
			iso_type, Elt,
			verbose_level);

		if (f_v) {
			cout << "surface_classify_wedge::identify_F13 "
				"a = " << a << " is isomorphic to iso_type "
				<< iso_type << ", an isomorphism is:" << endl;
			A->Group_element->element_print_quick(Elt, cout);
		}

		Iso_type[a] = iso_type;
		Nb_lines[a] = SO->Variety_object->Line_sets->Set_size[0];
		//Nb_E[a] = nb_E;
		FREE_OBJECT(SO);

	}

	FREE_int(Elt);
	if (f_v) {
		cout << "surface_classify_wedge::identify_F13 done" << endl;
	}
}

void surface_classify_wedge::identify_Bes(
	int *Iso_type, int *Nb_lines, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i, a, c;
	//int *coeff;
	int iso_type;
	int *Elt;

	if (f_v) {
		cout << "surface_classify_wedge::identify_Bes" << endl;
	}

	Elt = NEW_int(A->elt_size_in_int);
	cout << "surface_classify_wedge::identify_Bes "
			"looping over all a:" << endl;

	for (i = 0; i < q * q; i++) {
		Iso_type[i] = -1;
		//Nb_E[i] = -1;
	}
	for (a = 2; a < q; a++) {
		cout << "surface_classify_wedge::identify_Bes "
				"a = " << a << endl;

		for (c = 2; c < q; c++) {
			cout << "surface_classify_wedge::identify_Bes "
					"a = " << a << " c = " << c << endl;

			Iso_type[a * q + c] = -1;
			Nb_lines[a * q + c] = -1;
			//Nb_E[a * q + c] = -1;

			geometry::algebraic_geometry::surface_object *SO;

			SO = Surf->create_surface_bes(a, c, verbose_level);

			cout << "surface_classify_wedge::identify_Bes "
					"nb_lines = " << SO->Variety_object->Line_sets->Set_size[0] << endl;

			identify_surface(
					SO->Variety_object->eqn,
				iso_type, Elt,
				verbose_level);

			cout << "surface_classify_wedge::identify_Bes "
				"a = " << a << " c = " << c << " is isomorphic to iso_type "
				<< iso_type << ", an isomorphism is:" << endl;
			A->Group_element->element_print_quick(Elt, cout);

			Iso_type[a * q + c] = iso_type;
			Nb_lines[a * q + c] = SO->Variety_object->Line_sets->Set_size[0];
			//Nb_E[a * q + c] = nb_E;
			FREE_OBJECT(SO);
		}
	}

	FREE_int(Elt);
	if (f_v) {
		cout << "surface_classify_wedge::identify_Bes done" << endl;
	}
}

void surface_classify_wedge::stats(
		std::string &stats_prefix, int verbose_level)
{
	string prefix1;
	string prefix2;
	string prefix3;

	prefix1 = stats_prefix + "_A1";
	prefix2 = stats_prefix + "_A2";
	prefix3 = stats_prefix + "_A3";
	A->ptr->Action_pointer_stats->save_stats(prefix1, verbose_level - 1);
	A2->ptr->Action_pointer_stats->save_stats(prefix2, verbose_level - 1);
	Five_p1->A_on_neighbors->ptr->Action_pointer_stats->save_stats(prefix3, verbose_level - 1);
}



}}}}


