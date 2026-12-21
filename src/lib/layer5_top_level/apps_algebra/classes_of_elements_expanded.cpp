/*
 * classes_of_elements_expanded.cpp
 *
 *  Created on: Feb 25, 2025
 *      Author: betten
 */







#include "../../orbiter.h"

using namespace std;
using namespace orbiter::layer1_foundations;

namespace orbiter {
namespace layer5_applications {
namespace apps_algebra {


classes_of_elements_expanded::classes_of_elements_expanded()
{
	Record_birth();

	Classes = NULL;
	sims_G = NULL;
	Any_group = NULL;
	expand_by_go = 0;
	//std::string label;
	//std::string label_latex;

	Idx = NULL;
	nb_idx = 0;

	A_conj = NULL;

	Orbit_of_elements = NULL;

}



classes_of_elements_expanded::~classes_of_elements_expanded()
{
	Record_death();

	if (Idx) {
		FREE_int(Idx);
	}
	if (A_conj) {
		FREE_OBJECT(A_conj);
	}
	if (Orbit_of_elements) {
		FREE_OBJECT(Orbit_of_elements);
	}
}



void classes_of_elements_expanded::init(
		interfaces::conjugacy_classes_and_normalizers *Classes,
		groups::sims *sims_G,
		groups::any_group *Any_group,
		int expand_by_go,
		std::string &label,
		std::string &label_latex,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "classes_of_elements_expanded::init" << endl;
	}

	classes_of_elements_expanded::Classes = Classes;
	classes_of_elements_expanded::sims_G = sims_G;
	classes_of_elements_expanded::Any_group = Any_group;
	classes_of_elements_expanded::expand_by_go = expand_by_go;
	classes_of_elements_expanded::label = label;
	classes_of_elements_expanded::label_latex = label_latex;


	int i;

	Idx = NEW_int(Classes->nb_classes);
	miscellaneous::orbiter_kernel_system::file_io Fio;

	nb_idx = 0;
	for (i = 0; i < Classes->nb_classes; i++) {
		if (Classes->class_size[i] <= expand_by_go) {
			Idx[nb_idx++] = i;
		}
	}
	if (f_v) {
		cout << "classes_of_elements_expanded::init "
				"We found " << nb_idx
				<< "conjugacy classes of groups of order "
						"at most " << expand_by_go << endl;
		cout << "They are: ";
		Int_vec_print(cout, Idx, nb_idx);
		cout << endl;
	}

	//Sims_G = Any_group->Subgroup_gens->create_sims(verbose_level);



	int h, idx;



	if (f_v) {
		cout << "classes_of_elements_expanded::init "
				"before Any_group->A->create_induced_action_by_conjugation" << endl;
	}
	A_conj = Any_group->A->Induced_action->create_induced_action_by_conjugation(
			sims_G /*Base_group*/, false /* f_ownership */,
			false /* f_basis */, NULL /* old_G */,
			verbose_level - 2);
	if (f_v) {
		cout << "classes_of_elements_expanded::init "
				"after Any_group->A->create_induced_action_by_conjugation" << endl;
	}


	Orbit_of_elements = (orbit_of_elements **) NEW_pvoid(nb_idx);

	for (h = 0; h < nb_idx; h++) {

		if (f_v) {
			cout << "classes_of_elements_expanded::init "
					"class " << h << " / " << nb_idx << endl;
		}


		idx = Idx[h];



		Orbit_of_elements[h] = NEW_OBJECT(orbit_of_elements);

		if (f_v) {
			cout << "classes_of_elements_expanded::init "
					"before Orbit_of_elements->init" << endl;
		}

		Orbit_of_elements[h]->init(
				Any_group,
				sims_G,
				A_conj,
				Classes,
				idx,
				verbose_level - 3);

		if (f_v) {
			cout << "classes_of_elements_expanded::init "
					"after Orbit_of_elements->init" << endl;
		}

#if 0
		long int *Table;
		int orbit_length, set_size;

		Orbit_of_elements[h]->Orbits_P->get_table_of_orbits(
				Table,
				orbit_length, set_size, verbose_level);

		if (f_v) {
			cout << "classes_of_elements_expanded::init "
					"table of subgroups:" << endl;
			Lint_matrix_print(Table, orbit_length, set_size);
			cout << "classes_of_elements_expanded::init "
					"h=" << h << " idx=" << idx << " number of subgroups = " << orbit_length << endl;
		}
#endif



	}



	if (f_v) {
		cout << "classes_of_elements_expanded::init done" << endl;
	}
}


miscellaneous::data_structures::set_of_sets_lint *classes_of_elements_expanded::get_classes_as_set_of_sets(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "classes_of_elements_expanded::get_classes_as_set_of_sets" << endl;
	}

	miscellaneous::data_structures::set_of_sets_lint *SoS;

	SoS = NEW_OBJECT(miscellaneous::data_structures::set_of_sets_lint);

	int *Size;
	int i;

	Size = NEW_int(nb_idx);

	for (i = 0; i < nb_idx; i++) {
		Size[i] = Orbit_of_elements[i]->orbit_length;
	}

	SoS->init_basic(
			expand_by_go,
			nb_idx, Size, verbose_level);

	for (i = 0; i < nb_idx; i++) {
		Lint_vec_copy(Orbit_of_elements[i]->Table_of_elements, SoS->Sets[i], Size[i]);
	}

	if (f_v) {
		cout << "classes_of_elements_expanded::get_classes_as_set_of_sets done" << endl;
	}

	return SoS;

}

void classes_of_elements_expanded::report(
		std::string &label,
		std::string &label_tex,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "classes_of_elements_expanded::report" << endl;
	}

	{
		string fname;
		string title;
		string author, extra_praeamble;

		fname = label + "_report_classes_of_elements.tex";
		title = "The group $" + label_tex + "$";
		author = "";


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
				cout << "classes_of_elements_expanded::report "
						"before report2" << endl;
			}

			report2(ost, verbose_level - 1);

			if (f_v) {
				cout << "classes_of_elements_expanded::report "
						"after report2" << endl;
			}


			L.foot(ost);

		}
		miscellaneous::orbiter_kernel_system::file_io Fio;

		cout << "written file " << fname << " of size "
				<< Fio.file_size(fname) << endl;
	}


	if (f_v) {
		cout << "classes_of_elements_expanded::report done" << endl;
	}
}


void classes_of_elements_expanded::report2(
		std::ostream &ost,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "classes_of_elements_expanded::report2" << endl;
	}


	Classes->report_summary_table(ost, verbose_level);

	int h, idx;

	h = 0;
	for (idx = 0; idx < Classes->nb_classes; idx++) {

		if (f_v) {
			cout << "classes_of_elements_expanded::report2 "
					"reporting class " << idx << " / " << Classes->nb_classes
					<< " = " << Classes->Conjugacy_class[idx]->class_label() << endl;
		}

		if (f_v) {
			cout << "classes_of_elements_expanded::report2 "
					"before Classes->Conjugacy_class[idx]->report_single_class" << endl;
		}
		Classes->Conjugacy_class[idx]->report_single_class(ost, verbose_level - 1);
		if (f_v) {
			cout << "classes_of_elements_expanded::report2 "
					"after Classes->Conjugacy_class[idx]->report_single_class" << endl;
		}


		if (h < nb_idx && Idx[h] == idx) {

			std::string class_label;

			class_label = Classes->Conjugacy_class[h]->class_label();

			ost << "Class " << h << " / " << nb_idx << " is class "
					<< idx << " = " << class_label
					<< " of size " << Orbit_of_elements[h]->orbit_length << "\\\\" << endl;
			cout << "classes_of_subgroups_expanded::init "
					"Class size = " << Orbit_of_elements[h]->orbit_length << endl;

			int i;

			for (i = 0; i < Orbit_of_elements[h]->orbit_length; i++) {
				ost << Orbit_of_elements[h]->Table_of_elements[i];
				if (i < Orbit_of_elements[h]->orbit_length - 1) {
					ost << ", ";
				}
			}
			ost << "\\\\" << endl;
			ost << endl;
			ost << "\\bigskip" << endl;
			ost << endl;



			h++;
		}

	}

#if 0

	int h, idx;

	for (h = 0; h < nb_idx; h++) {



		idx = Idx[h];

		Classes->Conjugacy_class[idx]->report_single_class(ost, verbose_level - 1);

		std::string class_label;

		class_label = Classes->Conjugacy_class[idx]->class_label();

		ost << "Class " << h << " / " << nb_idx << " is class " << idx << " = " << class_label << " of size " << Orbit_of_elements[h]->orbit_length << "\\\\" << endl;
		cout << "classes_of_subgroups_expanded::init "
				"Class size = " << Orbit_of_elements[h]->orbit_length << endl;

		int i, j;

		for (i = 0; i < Orbit_of_elements[h]->orbit_length; i++) {
			ost << Orbit_of_elements[h]->Table_of_elements[i];
			if (i < Orbit_of_elements[h]->orbit_length - 1) {
				ost << ", ";
			}
		}
		ost << "\\\\" << endl;
		ost << endl;
		ost << "\\bigskip" << endl;
		ost << endl;

	}
#endif

	if (f_v) {
		cout << "classes_of_elements_expanded::report2 done" << endl;
	}
}


int classes_of_elements_expanded::find_element(
			long int elt_rk,
			int &class_idx, int &position, int verbose_level)
// returns true if the element was found
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "classes_of_elements_expanded::find_element" << endl;
	}

	miscellaneous::data_structures::sorting Sorting;


	int f_found;
	int j;

	f_found = false;

	class_idx = -1;
	position = -1;

	for (j = 0; j < nb_idx; j++) {
		if (Sorting.lint_vec_search(
				Orbit_of_elements[j]->Table_of_elements,
				Orbit_of_elements[j]->orbit_length,
				elt_rk, position, 0 /*verbose_level*/)) {
			f_found = true;
			class_idx = j;
			break;
		}
	}

	if (f_v) {
		cout << "classes_of_elements_expanded::find_element done" << endl;
	}
	return f_found;
}

int classes_of_elements_expanded::find_class_in_Idx(
		int order_of_elements, int class_idx, 
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "classes_of_elements_expanded::find_class_in_Idx" << endl;
	}
	int nb_classes;
	int h, cnt;


	nb_classes = Classes->nb_classes;

	cout << "classes_of_elements_expanded::find_class_in_Idx "
		"nb_classes = " << nb_classes << endl;
	cnt = 0;
	for (h = 0; h < nb_classes; h++) {
		if (Classes->class_order_of_element[h] == order_of_elements) {
			cout << "classes_of_elements_expanded::find_class "
				"class " << h << " consists of elements of order " << order_of_elements << endl;
			if (cnt == class_idx) {
				cout << "classes_of_elements_expanded::find_class_in_Idx found class, h=" << h << endl;
				break;
			}
			cnt++;
		}
	}
	if (h == nb_classes) {
		cout << "classes_of_elements_expanded::find_class_in_Idx "
		"did not find class order_of_elements =" << order_of_elements << " class_id=" << class_idx << endl;
		exit(1);
	}
	cout << "found class, h=" << h << endl;

	int idx;

	for (idx = 0; idx < nb_idx; idx++) {
		if (Idx[idx] == h) {
			cout << "classes_of_elements_expanded::find_class_in_Idx found class, idx=" << idx << endl;
			break;
		}
	}
	if (idx == nb_idx) {
		cout << "classes_of_elements_expanded::find_class_in_Idx did not find class" << endl;
		exit(1);
	}
	
	return idx;

}

}}}


