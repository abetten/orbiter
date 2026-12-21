/*
 * any_group.cpp
 *
 *  Created on: Sep 26, 2021
 *      Author: betten
 */



#include "../../layer2_discreta/discreta.h"
#include "../group_actions.h"


using namespace std;

namespace orbiter {
namespace layer3_group_actions {
namespace groups {


any_group::any_group()
{
	Record_birth();
	f_linear_group = false;
	LG = NULL;

	f_permutation_group = false;
	PGC = NULL;

	f_modified_group = false;
	MGC = NULL;

	f_perm_group_direct = false;

	A_base = NULL;
	A = NULL;

	//std::string label;
	//std::string label_tex;

	Subgroup_gens = NULL;
	Subgroup_sims = NULL;

	Any_group_linear = NULL;

	f_has_subgroup_lattice = false;
	Subgroup_lattice = NULL;

	f_has_class_data = false;
	class_data = NULL;

}

any_group::~any_group()
{
	Record_death();
	if (Any_group_linear) {
		FREE_OBJECT(Any_group_linear);
	}
	if (f_has_subgroup_lattice) {
		FREE_OBJECT(Subgroup_lattice);
	}
	if (f_has_class_data) {
		FREE_OBJECT(class_data);
	}
}


void any_group::init_basic(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::init_basic" << endl;
	}

	Any_group_linear = NEW_OBJECT(any_group_linear);
	Any_group_linear->init(this, verbose_level);

	if (f_v) {
		cout << "any_group::init_basic done" << endl;
	}
}


void any_group::init_linear_group(
		group_constructions::linear_group *LG, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::init_linear_group" << endl;
	}


	if (f_v) {
		cout << "any_group::init_linear_group before init_basic" << endl;
	}
	init_basic(verbose_level);
	if (f_v) {
		cout << "any_group::init_linear_group after init_basic" << endl;
	}

	f_linear_group = true;
	any_group::LG = LG;

	A_base = LG->A_linear;
	A = LG->A2;

	label.assign(LG->label);
	label_tex.assign(LG->label_tex);
	if (f_v) {
		cout << "any_group::init_linear_group label = " << label << endl;
		cout << "any_group::init_linear_group label_tex = " << label_tex << endl;
	}

	if (!LG->f_has_strong_generators) {
		cout << "any_group::init_linear_group "
				"!LG->f_has_strong_generators" << endl;
		exit(1);
	}
	Subgroup_gens = LG->Strong_gens;

	if (f_v) {
		cout << "any_group::init_linear_group "
				"before Subgroup_gens->create_sims" << endl;
	}
	Subgroup_sims = Subgroup_gens->create_sims(verbose_level - 2);
	if (f_v) {
		cout << "any_group::init_linear_group "
				"after Subgroup_gens->create_sims" << endl;
		cout << "any_group::init_linear_group group order is ";
		Subgroup_sims->print_group_order(cout);
		cout << endl;
	}

	if (f_v) {
		cout << "any_group::init_linear_group done" << endl;
	}
}

void any_group::init_permutation_group(
		group_constructions::permutation_group_create *PGC,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::init_permutation_group" << endl;
	}

	if (f_v) {
		cout << "any_group::init_permutation_group before init_basic" << endl;
	}
	init_basic(verbose_level);
	if (f_v) {
		cout << "any_group::init_permutation_group after init_basic" << endl;
	}

	f_permutation_group = true;
	any_group::PGC = PGC;

	A_base = PGC->A_initial;
	A = PGC->A2;

	label.assign(PGC->label);
	label_tex.assign(PGC->label_tex);
	if (f_v) {
		cout << "any_group::init_permutation_group label = " << label << endl;
		cout << "any_group::init_permutation_group label_tex = " << label_tex << endl;
	}

	if (!PGC->f_has_strong_generators) {
		cout << "any_group::init_permutation_group "
				"!PGC->f_has_strong_generators" << endl;
		exit(1);
	}
	Subgroup_gens = PGC->Strong_gens;

	if (f_v) {
		cout << "any_group::init_permutation_group "
				"before Subgroup_gens->create_sims_in_different_action" << endl;
	}
	Subgroup_sims = Subgroup_gens->create_sims_in_different_action(
			A_base, 0 /*verbose_level*/);
	//Subgroup_sims = Subgroup_gens->create_sims(verbose_level);
	if (f_v) {
		cout << "any_group::init_permutation_group "
				"after Subgroup_gens->create_sims_in_different_action" << endl;
	}

	if (f_v) {
		cout << "any_group::init_permutation_group done" << endl;
	}
}

void any_group::init_modified_group(
		group_constructions::modified_group_create *MGC, int verbose_level)
// creates a new sims object Subgroup_sims
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::init_modified_group" << endl;
	}

	if (f_v) {
		cout << "any_group::init_modified_group before init_basic" << endl;
	}
	init_basic(verbose_level);
	if (f_v) {
		cout << "any_group::init_modified_group after init_basic" << endl;
	}

	f_modified_group = true;
	any_group::MGC = MGC;

	A_base = MGC->A_base;
	A = MGC->A_modified;


	if (f_v) {
		cout << "any_group::init_modified_group A_base = " << A_base->label << endl;
		cout << "any_group::init_modified_group A = " << A->label << endl;
		cout << "any_group::init_modified_group base_action = " << A->get_base_action()->label << endl;
	}



	if (!MGC->f_has_strong_generators) {
		cout << "any_group::init_linear_group "
				"!PGC->f_has_strong_generators" << endl;
		exit(1);
	}




	Subgroup_gens = MGC->Strong_gens;

	if (f_v) {
		cout << "any_group::init_modified_group "
				"before Subgroup_gens->create_sims" << endl;
	}
	Subgroup_sims = Subgroup_gens->create_sims(
			verbose_level);
	if (f_v) {
		cout << "any_group::init_modified_group "
				"after Subgroup_gens->create_sims" << endl;
	}


	label.assign(MGC->label);
	label_tex.assign(MGC->label_tex);
	if (f_v) {
		cout << "any_group::init_modified_group label = " << label << endl;
		cout << "any_group::init_modified_group label_tex = " << label_tex << endl;
	}

	if (f_v) {
		cout << "any_group::init_modified_group done" << endl;
	}
}


void any_group::init_perm_group_direct(
		actions::action *A_perm,
		std::string &label, std::string &label_tex,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::init_perm_group_direct" << endl;
	}

	if (f_v) {
		cout << "any_group::init_perm_group_direct before init_basic" << endl;
	}
	init_basic(verbose_level);
	if (f_v) {
		cout << "any_group::init_perm_group_direct after init_basic" << endl;
	}

	f_perm_group_direct = true;

	A_base = A_perm;
	A = A_perm;

	Subgroup_gens = A_perm->Strong_gens;

	if (f_v) {
		cout << "any_group::init_perm_group_direct "
				"before Subgroup_gens->create_sims" << endl;
	}
	Subgroup_sims = Subgroup_gens->create_sims(
			verbose_level);
	if (f_v) {
		cout << "any_group::init_perm_group_direct "
				"after Subgroup_gens->create_sims" << endl;
	}

	any_group::label = label;
	any_group::label_tex = label_tex;
	if (f_v) {
		cout << "any_group::init_perm_group_direct label = " << label << endl;
		cout << "any_group::init_perm_group_direct label_tex = " << label_tex << endl;
	}

	if (f_v) {
		cout << "any_group::init_perm_group_direct done" << endl;
	}
}





#if 0
void any_group::create_latex_report(
		graphics::layered_graph_draw_options *O,
		int f_sylow, int f_group_table, //int f_classes,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "any_group::create_latex_report" << endl;
	}

	if (f_linear_group) {
		if (f_v) {
			cout << "any_group::create_latex_report linear group" << endl;
		}
		LG->create_latex_report(
				O,
				f_sylow, f_group_table, //f_classes,
				verbose_level);
	}
	else if (f_permutation_group) {
		if (f_v) {
			cout << "any_group::create_latex_report permutation group" << endl;
		}
		create_latex_report_for_permutation_group(
					O,
					verbose_level);
	}
	else if (f_modified_group) {
		if (f_v) {
			cout << "any_group::create_latex_report modified group" << endl;
		}
		create_latex_report_for_modified_group(
					O,
					verbose_level);

	}
	else {
		cout << "any_group::create_latex_report unknown type of group" << endl;
		exit(1);
	}

}
#endif




void any_group::create_latex_report(
		miscellaneous::graphics::draw_options *LG_Draw_options,
		groups::sims *Sims,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "any_group::create_latex_report" << endl;
	}
	if (f_v) {
		cout << "any_group::create_latex_report "
				"label = " << label << endl;
		cout << "any_group::create_latex_report "
				"label_tex = " << label_tex << endl;
	}

	{
		string fname;
		string title;
		string author, extra_praeamble;

		fname = label + "_report.tex";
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



			//actions::action_global Action_global;
			actions::action_latex_interface Action_latex_interface;

			if (f_v) {
				cout << "any_group::create_latex_report "
						"before Action_latex_interface.report" << endl;
			}
			Action_latex_interface.report(
					ost,
					label,
					label_tex,
					A,
					Subgroup_gens,
					Sims,
					LG_Draw_options,
					verbose_level);
			if (f_v) {
				cout << "any_group::create_latex_report "
						"after Action_latex_interface.report" << endl;
			}

			ost << endl;
			ost << "\\subsection*{Strong Generators}" << endl;
			ost << endl;

			if (f_v) {
				cout << "any_group::create_latex_report "
						"before Subgroup_gens->print_generators_tex" << endl;
			}

			cout << "Strong generators:\\\\" << endl;
			Subgroup_gens->print_generators_tex(ost);

			if (f_v) {
				cout << "any_group::create_latex_report "
						"after Subgroup_gens->print_generators_tex" << endl;
			}


			if (f_v) {
				cout << "any_group::create_latex_report after report" << endl;
			}


			L.foot(ost);

		}
		miscellaneous::orbiter_kernel_system::file_io Fio;

		cout << "written file " << fname << " of size "
				<< Fio.file_size(fname) << endl;
	}




	if (f_v) {
		cout << "any_group::create_latex_report done" << endl;
	}
}



void any_group::create_order_invariant(
		groups::sims *Sims,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "any_group::create_order_invariant" << endl;
	}

	{
		string fname;
		string title;
		string author, extra_praeamble;

		fname = label + "_order_invariant.tex";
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



			//actions::action_global Action_global;
			actions::action_latex_interface Action_latex_interface;


			if (f_v) {
				cout << "any_group::create_order_invariant "
						"before Action_latex_interface.report" << endl;
			}
			Action_latex_interface.report_order_invariant(
					ost,
					label,
					label_tex,
					A,
					Subgroup_gens,
					Sims,
					verbose_level);
			if (f_v) {
				cout << "any_group::create_order_invariant "
						"after Action_latex_interface.report" << endl;
			}

			ost << endl;
			ost << "\\subsection*{Strong Generators}" << endl;
			ost << endl;

			if (f_v) {
				cout << "any_group::create_order_invariant "
						"before Subgroup_gens->print_generators_tex" << endl;
			}

			cout << "Strong generators:\\\\" << endl;
			Subgroup_gens->print_generators_tex(ost);

			if (f_v) {
				cout << "any_group::create_order_invariant "
						"after Subgroup_gens->print_generators_tex" << endl;
			}



			if (f_v) {
				cout << "any_group::create_order_invariant after report" << endl;
			}


			L.foot(ost);

		}
		miscellaneous::orbiter_kernel_system::file_io Fio;

		cout << "written file " << fname << " of size "
				<< Fio.file_size(fname) << endl;
	}

	if (f_v) {
		cout << "any_group::create_order_invariant done" << endl;
	}
}

void any_group::create_group_table_report(
		miscellaneous::graphics::draw_options *LG_Draw_options,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "any_group::create_group_table_report" << endl;
	}
	if (f_v) {
		cout << "any_group::create_group_table_report "
				"label = " << label << endl;
		cout << "any_group::create_group_table_report "
				"label_tex = " << label_tex << endl;
	}

	{
		string fname;
		string title;
		string author, extra_praeamble;

		fname = label + "_group_table_report.tex";
		title = "The group table of $" + label_tex + "$";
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


			//actions::action_global Action_global;
			actions::action_latex_interface Action_latex_interface;


			if (f_v) {
				cout << "any_group::create_group_table_report "
						"before Action_latex_interface.report_group_table" << endl;
			}
			Action_latex_interface.report_group_table(
					ost,
					label,
					label_tex,
					A,
					Subgroup_gens,
					LG_Draw_options,
					verbose_level);
			if (f_v) {
				cout << "any_group::create_group_table_report "
						"after Action_latex_interface.report_group_table" << endl;
			}


			L.foot(ost);

		}
		miscellaneous::orbiter_kernel_system::file_io Fio;

		cout << "written file " << fname << " of size "
				<< Fio.file_size(fname) << endl;
	}




	if (f_v) {
		cout << "any_group::create_group_table_report done" << endl;
	}
}




void any_group::create_report_sylow_subgroups(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "any_group::create_report_sylow_subgroups" << endl;
	}
	if (f_v) {
		cout << "any_group::create_report_sylow_subgroups "
				"label = " << label << endl;
		cout << "any_group::create_report_sylow_subgroups "
				"label_tex = " << label_tex << endl;
	}

	{
		string fname;
		string title;
		string author, extra_praeamble;

		fname = label + "_sylow_report.tex";
		title = "The Sylow structure of $" + label_tex + "$";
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


			//actions::action_global Action_global;
			actions::action_latex_interface Action_latex_interface;


			if (f_v) {
				cout << "any_group::create_report_sylow_subgroups "
						"before Action_latex_interface.report_sylow" << endl;
			}
			Action_latex_interface.report_sylow(
					ost,
					label,
					label_tex,
					A,
					Subgroup_gens,
					verbose_level);
			if (f_v) {
				cout << "any_group::create_report_sylow_subgroups "
						"after Action_latex_interface.report_sylow" << endl;
			}


			L.foot(ost);

		}
		miscellaneous::orbiter_kernel_system::file_io Fio;

		cout << "written file " << fname << " of size "
				<< Fio.file_size(fname) << endl;
	}




	if (f_v) {
		cout << "any_group::create_report_sylow_subgroups done" << endl;
	}
}




void any_group::export_group_table(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "any_group::export_group_table" << endl;
	}



	string fname;
	int *Table;
	long int n;

	if (f_v) {
		cout << "any_group::export_group_table "
				"before create_group_table" << endl;
	}
	create_group_table(Table, n, verbose_level);
	if (f_v) {
		cout << "any_group::export_group_table "
				"after create_group_table" << endl;
	}


	miscellaneous::orbiter_kernel_system::file_io Fio;


	fname = label + "_group_table.csv";

	Fio.Csv_file_support->int_matrix_write_csv(
			fname, Table, n, n);
	if (f_v) {
		cout << "Written file " << fname << " of size " << Fio.file_size(fname) << endl;
	}

	FREE_int(Table);

	if (f_v) {
		cout << "any_group::export_group_table done" << endl;
	}


}


void any_group::do_export_orbiter(
		actions::action *A2, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::do_export_orbiter" << endl;
	}

	string fname;
	miscellaneous::orbiter_kernel_system::file_io Fio;

	if (f_v) {
		cout << "any_group::do_export_orbiter label=" << label << endl;
	}
	fname = label + ".makefile";
	{
		ofstream fp(fname);

		if (Subgroup_gens) {
			if (f_v) {
				cout << "any_group::do_export_orbiter "
						"using Subgroup_gens" << endl;
			}
			Subgroup_gens->export_to_orbiter_as_bsgs(A2,
					fname, label, label_tex, verbose_level);
		}
		else if (A->f_has_strong_generators) {
			if (f_v) {
				cout << "any_group::do_export_orbiter "
						"using A_base->Strong_gens" << endl;
			}
			A_base->export_to_orbiter_as_bsgs(fname,
					label, label_tex, A_base->Strong_gens, verbose_level);
		}
		else {
			cout << "any_group::do_export_orbiter "
					"no generators to export" << endl;
			exit(1);
		}

	}
	cout << "Written file " << fname << " of size " << Fio.file_size(fname) << endl;


	if (f_v) {
		cout << "any_group::do_export_orbiter done" << endl;
	}
}



void any_group::do_export_gap(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::do_export_gap" << endl;
	}

	string fname;
	miscellaneous::orbiter_kernel_system::file_io Fio;

	fname = label + "_generators.gap";
	{
		ofstream ost(fname);

		ost << "LoadPackage(\"fining\");" << endl;


		groups::strong_generators *SG;

		SG = get_strong_generators();

		if (A->is_matrix_group()) {
			if (f_v) {
				cout << "any_group::do_export_gap "
						"before SG->export_fining" << endl;
			}
			SG->export_fining(A, ost, verbose_level);
			if (f_v) {
				cout << "any_group::do_export_gap "
						"after SG->export_fining" << endl;
			}
		}

	}
	if (f_v) {
		cout << "any_group::do_export_gap "
			"Written file " << fname << " of size " << Fio.file_size(fname) << endl;
	}


	if (f_v) {
		cout << "any_group::do_export_gap done" << endl;
	}
}

void any_group::do_export_magma(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::do_export_magma" << endl;
	}

	string fname;
	miscellaneous::orbiter_kernel_system::file_io Fio;

	fname = label + "_generators.magma";
	{
		ofstream fp(fname);
		groups::strong_generators *SG;

		SG = get_strong_generators();

		SG->export_magma(A, fp, verbose_level);
	}
	if (f_v) {
		cout << "Written file " << fname << " of size " << Fio.file_size(fname) << endl;
	}


	if (f_v) {
		cout << "any_group::do_export_magma done" << endl;
	}
}


void any_group::do_canonical_image_GAP(
		std::string &input_set_text,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::do_canonical_image_GAP" << endl;
	}

	string fname;
	miscellaneous::orbiter_kernel_system::file_io Fio;

	fname = label + "_canonical_image.gap";
	{
		ofstream ost(fname);
		groups::strong_generators *SG;

		SG = get_strong_generators();
		SG->canonical_image_GAP(input_set_text, ost, verbose_level);
	}
	if (f_v) {
		cout << "Written file " << fname << " of size "
				<< Fio.file_size(fname) << endl;
	}


	if (f_v) {
		cout << "any_group::do_canonical_image_GAP done" << endl;
	}
}

void any_group::do_canonical_image_orbiter(
		std::string &input_set_text,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::do_canonical_image_orbiter" << endl;
	}

	{
		groups::strong_generators *SG;

		SG = get_strong_generators();
		SG->canonical_image_orbiter(input_set_text, verbose_level);
	}


	if (f_v) {
		cout << "any_group::do_canonical_image_orbiter done" << endl;
	}
}


void any_group::create_group_table(
		int *&Table, long int &n, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::create_group_table" << endl;
	}
	int goi;



	goi = Subgroup_sims->group_order_lint();

	if (f_v) {
			cout << "any_group::create_group_table group order = " << goi << endl;
	}


	Subgroup_sims->create_group_table(Table, n, verbose_level);

	if (n != goi) {
		cout << "any_group::create_group_table n != goi" << endl;
		exit(1);
	}


	if (f_v) {
		cout << "any_group::create_group_table done" << endl;
	}
}

void any_group::normalizer(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::normalizer" << endl;
	}
	string fname_magma_prefix;
	groups::sims *G;
	groups::sims *H;
	groups::strong_generators *gens_N;
	algebra::ring_theory::longinteger_object N_order;
	algebra::ring_theory::longinteger_object G_order;
	algebra::ring_theory::longinteger_object H_order;



	fname_magma_prefix = label + "_normalizer";


	H = Subgroup_gens->create_sims(verbose_level);

	if (f_linear_group) {
		if (f_v) {
			cout << "any_group::normalizer before LG->initial_strong_gens->create_sims" << endl;
		}
		G = LG->initial_strong_gens->create_sims(verbose_level);
		if (f_v) {
			cout << "any_group::normalizer after LG->initial_strong_gens->create_sims" << endl;
		}
	}
	else if (f_permutation_group) {
		if (f_v) {
			cout << "any_group::normalizer before PGC->A_initial->Strong_gens->create_sims" << endl;
		}
		G = PGC->A_initial->Strong_gens->create_sims(verbose_level);
		if (f_v) {
			cout << "any_group::normalizer after PGC->A_initial->Strong_gens->create_sims" << endl;
		}
	}
	else if (f_modified_group) {
		if (f_v) {
			cout << "any_group::normalizer before MGC->A_modified->Strong_gens->create_sims" << endl;
		}
		G = MGC->A_modified->Strong_gens->create_sims(verbose_level);
		//G = MGC->A_previous->Strong_gens->create_sims(verbose_level);
		if (f_v) {
			cout << "any_group::normalizer after MGC->A_modified->Strong_gens->create_sims" << endl;
		}
	}
	else if (f_perm_group_direct) {
		if (f_v) {
			cout << "any_group::normalizer before PGC->A_initial->Strong_gens->create_sims" << endl;
		}
		G = PGC->A_initial->Strong_gens->create_sims(verbose_level);
		if (f_v) {
			cout << "any_group::normalizer after PGC->A_initial->Strong_gens->create_sims" << endl;
		}
	}
	else {
		cout << "any_group::normalizer unknown type of group" << endl;
		exit(1);
	}

	//G = LG->initial_strong_gens->create_sims(verbose_level);
	//H = LG->Strong_gens->create_sims(verbose_level);


	interfaces::magma_interface M;


	if (f_v) {
		cout << "any_group::normalizer group order G = " << G->group_order_lint() << endl;
		cout << "any_group::normalizer group order H = " << H->group_order_lint() << endl;
	}

	if (f_v) {
		cout << "any_group::normalizer before M.normalizer_using_MAGMA" << endl;
	}

	M.normalizer_using_MAGMA(
			A, fname_magma_prefix,
			G, H, gens_N, verbose_level);


	if (f_v) {
		cout << "any_group::normalizer after M.normalizer_using_MAGMA" << endl;
	}

	G->group_order(G_order);
	H->group_order(H_order);
	gens_N->group_order(N_order);

	if (f_v) {
		cout << "any_group::normalizer group order G = " << G->group_order_lint() << endl;
		cout << "any_group::normalizer group order H = " << H_order << endl;
	}
	if (f_v) {
		cout << "any_group::normalizer group order N = " << N_order << endl;
		cout << "any_group::normalizer "
				"Strong generators for the normalizer of H are:" << endl;
		gens_N->print_generators_tex(cout);
		cout << "any_group::normalizer "
				"Strong generators for the normalizer of H as permutations are:" << endl;
		gens_N->print_generators_as_permutations();
	}




	{
		string fname, title, author, extra_praeamble;

		fname = fname_magma_prefix + ".tex";
		title = "Normalizer of subgroup $" + label_tex + "$";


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

			ost << "\\noindent The group $" << label_tex << "$ "
					"of order " << H_order << " is:\\\\" << endl;
			Subgroup_gens->print_generators_tex(ost);

			ost << "\\bigskip" << endl;

			ost << "Inside the group of order " << G_order << ", "
					"the normalizer has order " << N_order << ":\\\\" << endl;
			if (f_v) {
				cout << "group_theoretic_activity::normalizer before report" << endl;
			}
			gens_N->print_generators_tex(ost);

			if (f_v) {
				cout << "group_theoretic_activity::normalizer after report" << endl;
			}


			L.foot(ost);

		}
		miscellaneous::orbiter_kernel_system::file_io Fio;

		cout << "written file " << fname << " of size "
				<< Fio.file_size(fname) << endl;
	}



	if (f_v) {
		cout << "any_group::normalizer done" << endl;
	}
}

void any_group::centralizer(
		std::string &element_label,
		std::string &element_description_text,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::centralizer" << endl;
	}

	interfaces::magma_interface Magma;
	groups::sims *S;
	groups::strong_generators *SG;

	SG = get_strong_generators();

	S = SG->create_sims(verbose_level);

	if (f_v) {
		cout << "any_group::centralizer "
				"before Magma.centralizer_of_element" << endl;
	}
	Magma.centralizer_of_element(
			A, S,
			element_description_text,
			element_label, verbose_level);
	if (f_v) {
		cout << "any_group::centralizer "
				"after Magma.centralizer_of_element" << endl;
	}

	FREE_OBJECT(S);

	if (f_v) {
		cout << "any_group::centralizer done" << endl;
	}
}

#if 0
void any_group::permutation_representation_of_element(
		std::string &element_description_text,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::permutation_representation_of_element" << endl;
	}

	algebra_global_with_action Algebra;

	if (f_v) {
		cout << "any_group::permutation_representation_of_element "
				"before Algebra.permutation_representation_of_element" << endl;
	}
	Algebra.permutation_representation_of_element(
			A,
			element_description_text,
			verbose_level);
	if (f_v) {
		cout << "any_group::permutation_representation_of_element "
				"after Algebra.permutation_representation_of_element" << endl;
	}

	if (f_v) {
		cout << "any_group::permutation_representation_of_element done" << endl;
	}
}
#endif

void any_group::normalizer_of_cyclic_subgroup(
		std::string &element_label,
		std::string &element_description_text,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::normalizer_of_cyclic_subgroup" << endl;
	}

	interfaces::magma_interface M;
	groups::sims *S;
	groups::strong_generators *SG;

	SG = get_strong_generators();
	S = SG->create_sims(verbose_level);

	if (f_v) {
		cout << "any_group::normalizer_of_cyclic_subgroup "
				"before M.normalizer_of_cyclic_subgroup" << endl;
	}
	M.normalizer_of_cyclic_subgroup(
			A, S,
			element_description_text,
			element_label, verbose_level);
	if (f_v) {
		cout << "any_group::normalizer_of_cyclic_subgroup "
				"after M.normalizer_of_cyclic_subgroup" << endl;
	}

	FREE_OBJECT(S);

	if (f_v) {
		cout << "any_group::normalizer_of_cyclic_subgroup done" << endl;
	}
}


void any_group::do_find_subgroups(
		int order_of_subgroup,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::do_find_subgroups" << endl;
	}

	interfaces::magma_interface M;
	groups::sims *S;
	groups::strong_generators *SG;

	SG = get_strong_generators();

	int nb_subgroups;
	groups::strong_generators *H_gens;
	groups::strong_generators *N_gens;


	S = SG->create_sims(verbose_level);

	if (f_v) {
		cout << "any_group::do_find_subgroups "
				"before M.find_subgroups" << endl;
	}
	M.find_subgroups(
			A, S,
			order_of_subgroup,
			A->label,
			nb_subgroups,
			H_gens,
			N_gens,
			verbose_level);
	if (f_v) {
		cout << "any_group::do_find_subgroups "
				"after M.find_subgroups" << endl;
	}


	if (f_v) {
		cout << "any_group::do_find_subgroups "
				"We found " << nb_subgroups << " subgroups" << endl;
	}


	string fname;
	string title;
	string author;

	author.assign("Orbiter");
	string extras_for_preamble;

	miscellaneous::orbiter_kernel_system::file_io Fio;

	fname = A->label + "_report.tex";



	title = "Subgroups of order $" + std::to_string(order_of_subgroup) + "$ in $" + A->label_tex + "$";


	{
		ofstream fp(fname);
		miscellaneous::l1_interfaces::latex_interface L;

		L.head(
				fp,
				false /* f_book */, true /* f_title */,
				title, author,
				false /*f_toc*/, false /* f_landscape*/, false /* f_12pt*/,
				true /*f_enlarged_page*/, true /* f_pagenumbers*/,
				extras_for_preamble);

		actions::action_latex_interface Action_latex_interface;

		Action_latex_interface.report_groups_and_normalizers(
				A, fp,
				nb_subgroups, H_gens, N_gens,
				verbose_level);

		L.foot(fp);
	}

	cout << "Written file " << fname << " of size " << Fio.file_size(fname) << endl;


	FREE_OBJECT(S);
	FREE_OBJECTS(H_gens);
	FREE_OBJECTS(N_gens);


	if (f_v) {
		cout << "any_group::do_find_subgroups done" << endl;
	}
}

void any_group::proportion_of_generating_sets_of_size_k(
		int k,
		long int &nb_win,
		long int &nb_total,
		long int &goi,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::proportion_of_generating_sets_of_size_k" << endl;
	}

	nb_win = 0;
	nb_total = 0;


	algebra::ring_theory::longinteger_domain D;
	groups::sims *Sims;


	Sims = get_sims();


	algebra::ring_theory::longinteger_object target_go;

	Sims->group_order(target_go);

	combinatorics::other_combinatorics::combinatorics_domain Combinatorics_domain;

	long int *set;
	long int n, rk, N;

	n = target_go.as_lint();

	N = Combinatorics_domain.binomial_lint(
			n, k);

	nb_total = N;

	set = NEW_lint(k);

	for (rk = 0; rk < N; rk++) {

		Combinatorics_domain.unrank_k_subset_lint(
			rk, set, n, k);

		if (f_v) {
			cout << "any_group::proportion_of_generating_sets_of_size_k "
					"subset " << rk << " / " << N << endl;
		}

		data_structures_groups::vector_ge *gens;

		gens = Sims->get_vector_of_elements_by_rank(
				set, k, 0 /* verbose_level */);

#if 0
		gens = NEW_OBJECT(data_structures_groups::vector_ge);

		gens->init(A, 0/*verbose_level*/);
		gens->allocate(k, 0/*verbose_level*/);

		int i;

		for (i = 0; i < k; i++) {

			Sims->element_unrank_lint(
					set[i], gens->ith(i), verbose_level - 2);

		}
#endif


		algebra::ring_theory::longinteger_object go;
		groups::sims *S;

		A->generate_group_without_target_go(gens, S, verbose_level - 2);


		S->group_order(go);

		if (D.compare(
				go, target_go) == 0) {

			if (f_v) {
				cout << "any_group::proportion_of_generating_sets_of_size_k success "
						"success: iteration " << rk << " we found a generating set of size " << k << endl;
				cout << "any_group::proportion_of_generating_sets_of_size_k success "
						"go = " << go << endl;
				cout << "any_group::proportion_of_generating_sets_of_size_k success "
						"target_go = " << target_go << endl;
				cout << "any_group::proportion_of_generating_sets_of_size_k success "
						"generating subset: ";
				Lint_vec_print(cout, set, k);
				cout << endl;



#if 0
				int i;

				for (i = 0; i < k; i++) {

					Sims->element_unrank_lint(
							set[i], gens->ith(i), verbose_level - 2);

				}
#endif

				int i;

				for (i = 0; i < k; i++) {

					A->Group_element->element_print_quick(
							gens->ith(i), cout);
					cout << endl;

				}

			}

			nb_win++;
		}


		FREE_OBJECT(S);
		FREE_OBJECT(gens);

	}

	FREE_lint(set);
	//FREE_OBJECT(Sims);


	if (f_v) {
		cout << "any_group::proportion_of_generating_sets_of_size_k done" << endl;
	}
}


void any_group::proportion_of_generating_sets_of_size_k_using_orbits(
		int k,
		std::string &fname_orbits,
		std::string &column_label_representatives,
		std::string &column_label_orbit_length,
		long int &nb_orbits,
		long int &nb_good_orbits,
		long int &nb_win,
		long int &nb_total,
		long int &goi,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::proportion_of_generating_sets_of_size_k_using_orbits" << endl;
		cout << "any_group::proportion_of_generating_sets_of_size_k_using_orbits k = " << k << endl;
		cout << "any_group::proportion_of_generating_sets_of_size_k_using_orbits fname_orbits = " << fname_orbits << endl;
	}

	nb_win = 0;
	nb_good_orbits = 0;
	nb_total = 0;

	long int nb_total_seen = 0;


	algebra::ring_theory::longinteger_domain D;
	groups::sims *Sims;


	Sims = get_sims();


	algebra::ring_theory::longinteger_object target_go;

	Sims->group_order(target_go);

	miscellaneous::orbiter_kernel_system::file_io Fio;
	std::string *col_label;
	std::string *Table;
	int m, nb_cols;

	if (f_v) {
		cout << "any_group::proportion_of_generating_sets_of_size_k_using_orbits "
				"before Fio.Csv_file_support->read_table_of_strings" << endl;
	}

	Fio.Csv_file_support->read_table_of_strings(
			fname_orbits, col_label,
			Table, m, nb_cols,
			verbose_level);

	if (f_v) {
		cout << "any_group::proportion_of_generating_sets_of_size_k_using_orbits "
				"after Fio.Csv_file_support->read_table_of_strings" << endl;
	}


	nb_orbits = m;


	if (f_v) {
		cout << "any_group::proportion_of_generating_sets_of_size_k_using_orbits "
				"Number of orbits = " << nb_orbits << endl;
	}


	combinatorics::other_combinatorics::combinatorics_domain Combinatorics_domain;

	long int n;
	int row;
	int idx_reps = -1, j;
	int idx_OL = -1;

	for (j = 0; j < nb_cols; j++) {
		if (col_label[j] == column_label_representatives) {
			idx_reps = j;
			break;
		}
	}
	if (idx_reps == -1) {
		cout << "any_group::proportion_of_generating_sets_of_size_k_using_orbits "
				"could not find column " << column_label_representatives << endl;
		exit(1);
	}

	for (j = 0; j < nb_cols; j++) {
		if (col_label[j] == column_label_orbit_length) {
			idx_OL = j;
			break;
		}
	}
	if (idx_OL == -1) {
		cout << "any_group::proportion_of_generating_sets_of_size_k_using_orbits "
				"could not find column " << column_label_orbit_length << endl;
		exit(1);
	}

	n = target_go.as_lint();

	nb_total = Combinatorics_domain.binomial_lint(n, k);

	//nb_total = N;

	miscellaneous::data_structures::string_tools String_tools;


	nb_good_orbits = 0;

	int *F_orbit_is_good;

	F_orbit_is_good = NEW_int(nb_orbits);
	Int_vec_zero(F_orbit_is_good, nb_orbits);


	for (row = 0; row < nb_orbits; row++) {

		//Combinatorics_domain.unrank_k_subset(rk, set, n, k);

		if (f_v) {
			cout << "any_group::proportion_of_generating_sets_of_size_k_using_orbits "
					"orbit " << row << " / " << nb_orbits
					<< " nb_good_orbits = " << nb_good_orbits
					<< " nb_win = " << nb_win
					<< endl;
		}

		int *set;
		int sz;



		data_structures_groups::vector_ge *gens;

		gens = NEW_OBJECT(data_structures_groups::vector_ge);

		gens->init(A, 0/*verbose_level*/);
		gens->allocate(k, 0/*verbose_level*/);



		std::string reps;

		String_tools.drop_quotes(
				Table[row * nb_cols + idx_reps], reps);

		Int_vec_scan(reps, set, sz);

		if (sz != k) {
			cout << "any_group::proportion_of_generating_sets_of_size_k_using_orbits sz != k" << endl;
			cout << "any_group::proportion_of_generating_sets_of_size_k_using_orbits sz = " << sz << endl;
			cout << "any_group::proportion_of_generating_sets_of_size_k_using_orbits k = " << k << endl;
			exit(1);
		}


		int i;

		for (i = 0; i < k; i++) {

			Sims->element_unrank_lint(
					set[i], gens->ith(i), verbose_level - 2);

		}

		algebra::ring_theory::longinteger_object go;
		groups::sims *S;

		A->generate_group_without_target_go(gens, S, verbose_level - 2);


		S->group_order(go);

		if (D.compare(
				go, target_go) == 0) {

			if (f_v) {
				cout << "any_group::proportion_of_generating_sets_of_size_k_using_orbits success "
						"success: orbit " << row << " / " << nb_orbits
						<< " is a generating set of size " << k
						<< " nb_good_orbits=" << nb_good_orbits << endl;
				cout << "any_group::proportion_of_generating_sets_of_size_k_using_orbits success "
						"go = " << go << endl;
				cout << "any_group::proportion_of_generating_sets_of_size_k_using_orbits success "
						"target_go = " << target_go << endl;
				cout << "any_group::proportion_of_generating_sets_of_size_k_using_orbits success "
						"generating subset: ";
				Int_vec_print(cout, set, k);
				cout << endl;

				for (i = 0; i < k; i++) {

					Sims->element_unrank_lint(
							set[i], gens->ith(i), verbose_level - 2);

				}

				for (i = 0; i < k; i++) {

					A->Group_element->element_print_quick(
							gens->ith(i), cout);
					cout << endl;

				}

			}

			F_orbit_is_good[row] = true;

			nb_good_orbits++;

			nb_win += std::stoi(Table[row * nb_cols + idx_OL]);
		}

		nb_total_seen += std::stoi(Table[row * nb_cols + idx_OL]);

		FREE_int(set);

		FREE_OBJECT(S);
		FREE_OBJECT(gens);

	}

	if (nb_total_seen != nb_total) {
		cout << "any_group::proportion_of_generating_sets_of_size_k_using_orbits nb_total_seen != nb_total" << endl;
		exit(1);
	}

	cout << "Number of good orbits = " << nb_good_orbits << endl;
	cout << "The good orbits are: " << endl;


	{
		string fname_out;

		fname_out = fname_orbits;

		String_tools.chop_off_extension(fname_out);

		fname_out += "_pair_generators.csv";

		ofstream ost(fname_out);

		int nb;

		nb = 0;

		ost << "Row,OrbitIdx,Reps,OrbitLength" << endl;

		for (row = 0; row < nb_orbits; row++) {
			if (F_orbit_is_good[row]) {

				ost << nb << "," << row << ",";

				string reps;

				String_tools.drop_quotes(
						Table[row * nb_cols + idx_reps], reps);

				ost << "\"" << reps << "\"" << ",";
				ost << std::stoi(Table[row * nb_cols + idx_OL]);
				ost << endl;

				nb++;
			}
		}
		ost << "END" << endl;

	}


	{
		string fname_out;

		fname_out = fname_orbits;

		String_tools.chop_off_extension(fname_out);

		fname_out += "_pair_generating.csv";

		ofstream ost(fname_out);


		ost << "Row,PairGenerating" << endl;

		for (row = 0; row < nb_orbits; row++) {

			ost << row << "," << F_orbit_is_good[row] << endl;

		}
		ost << "END" << endl;

	}


	//FREE_OBJECT(Sims);


	if (f_v) {
		cout << "any_group::proportion_of_generating_sets_of_size_k_using_orbits done" << endl;
	}
}



int any_group::find_small_generating_set(
		int desired_size,
		int max_attempts,
		data_structures_groups::vector_ge *&generating_set_small,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::find_small_generating_set" << endl;
	}

	int f_success = false;


	algebra::ring_theory::longinteger_domain D;
	groups::sims *H;
	//groups::strong_generators *SG;

	//SG = get_strong_generators();

	int cnt;


	//Sims = SG->create_sims(verbose_level);
	H = Subgroup_sims;

	cnt = 0;

	algebra::ring_theory::longinteger_object target_go;

	H->group_order(target_go);

	while (true) {

		if (f_v) {
			cout << "any_group::find_small_generating_set attempt " << cnt << endl;
		}

		data_structures_groups::vector_ge *gens;

		gens = NEW_OBJECT(data_structures_groups::vector_ge);

		gens->init(A, 0/*verbose_level*/);
		gens->allocate(desired_size, 0/*verbose_level*/);

		int i;

		for (i = 0; i < desired_size; i++) {

			A->Group_element->random_element(
					H, gens->ith(i), verbose_level - 2);

		}


		algebra::ring_theory::longinteger_object go;
		groups::sims *S;

		A->generate_group_without_target_go(gens, S, verbose_level - 2);


		S->group_order(go);

		if (D.compare(
				go, target_go) == 0) {

			if (f_v) {
				cout << "any_group::find_small_generating_set success "
						"success: attempt " << cnt << " we found a small generating set of size " << desired_size << endl;
				cout << "any_group::find_small_generating_set success "
						"go = " << go << endl;
				cout << "any_group::find_small_generating_set success "
						"target_go = " << target_go << endl;
			}

			f_success = true;
			generating_set_small = gens;
			FREE_OBJECT(S);
			break;
		}


		FREE_OBJECT(S);
		FREE_OBJECT(gens);

		cnt++;

		if (cnt >= max_attempts) {
			f_success = false;
			break;
		}
	}

	//FREE_OBJECT(H);

	if (f_v) {
		cout << "any_group::find_small_generating_set f_success = " << f_success << " number of attempts = " << cnt << endl;
	}
	return f_success;
}


void any_group::print_elements(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::print_elements" << endl;
	}

	//groups::strong_generators *SG;

	//SG = get_strong_generators();


	groups::sims *H;

	//H = SG->create_sims(verbose_level);
	H = Subgroup_sims;

	//cout << "group order G = " << G->group_order_int() << endl;
	cout << "group order H = " << H->group_order_lint() << endl;

	int *Elt;
	algebra::ring_theory::longinteger_object go;
	int i; //, cnt;

	Elt = NEW_int(A->elt_size_in_int);
	H->group_order(go);


	//cnt = 0;
	for (i = 0; i < go.as_lint(); i++) {
		H->element_unrank_lint(i, Elt);

		cout << "Element " << setw(5) << i << " / "
				<< go.as_int() << ":" << endl;
		A->Group_element->element_print(Elt, cout);
		cout << endl;
		A->Group_element->element_print_as_permutation(Elt, cout);
		cout << endl;



	}
	FREE_int(Elt);
	if (f_v) {
		cout << "any_group::print_elements done" << endl;
	}
}

void any_group::print_elements_tex(
		int f_override_action, actions::action *A_special,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::print_elements_tex" << endl;
	}

	miscellaneous::orbiter_kernel_system::file_io Fio;

	//groups::strong_generators *SG;


	//SG = get_strong_generators();

	groups::sims *H;

	//H = SG->create_sims(verbose_level);
	H = Subgroup_sims;

	if (f_v) {
		cout << "any_group::print_elements_tex "
				"group order H = " << H->group_order_lint() << endl;
	}

	int *Elt;
	algebra::ring_theory::longinteger_object go;

	Elt = NEW_int(A->elt_size_in_int);
	H->group_order(go);

	string fname;

	fname = label + "_elements.tex";


	{
		ofstream fp(fname);
		miscellaneous::l1_interfaces::latex_interface L;
		L.head_easy(fp);

		H->print_all_group_elements_tex(fp,
				//f_with_permutation,
				f_override_action, A_special);
		//H->print_all_group_elements_tree(fp);
		//H->print_all_group_elements_with_permutations_tex(fp);

		//Schreier.print_and_list_orbits_tex(fp);


		L.foot(fp);
	}
	if (f_v) {
		cout << "any_group::print_elements_tex "
				"Written file " << fname
				<< " of size " << Fio.file_size(fname) << endl;
	}



	FREE_int(Elt);

	if (f_v) {
		cout << "any_group::print_elements_tex done" << endl;
	}
}


void any_group::make_element_tree(
		int f_override_action, actions::action *A_special,
		int verbose_level)
// uses the sims object Subgroup_sims. Does not create a new sims object.
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::make_element_tree" << endl;
	}

	miscellaneous::orbiter_kernel_system::file_io Fio;

	//groups::strong_generators *SG;


	//SG = get_strong_generators();

	groups::sims *H;

	//H = SG->create_sims(verbose_level);

	H = Subgroup_sims;

	if (f_v) {
		cout << "any_group::print_elements_tex "
				"group order H = " << H->group_order_lint() << endl;
	}

	algebra::ring_theory::longinteger_object go;

	H->group_order(go);

	string fname;

	fname = label + "_elements_tree.txt";


	{
		ofstream fp(fname);
		miscellaneous::l1_interfaces::latex_interface L;
		//L.head_easy(fp);

		//H->print_all_group_elements_tex(fp);
		H->print_all_group_elements_tree(fp);
		//H->print_all_group_elements_with_permutations_tex(fp);

		//Schreier.print_and_list_orbits_tex(fp);

		fp << -1 << endl;

		//L.foot(fp);
	}
	if (f_v) {
		cout << "any_group::print_elements_tex "
				"Written file " << fname
				<< " of size " << Fio.file_size(fname) << endl;
	}

	if (f_v) {
		cout << "any_group::make_element_tree done" << endl;
	}
}

void any_group::order_of_products_of_elements_by_rank(
		std::string &Elements_text,
		int verbose_level)
// uses the sims object Subgroup_sims. Does not create a new sims object.
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::order_of_products_of_elements_by_rank" << endl;
	}

	//groups::strong_generators *SG;


	//SG = get_strong_generators();

	groups::sims *H;

	//H = SG->create_sims(verbose_level);
	H = Subgroup_sims;

	//cout << "group order G = " << G->group_order_int() << endl;
	cout << "group order H = " << H->group_order_lint() << endl;

	int *Elt;
	algebra::ring_theory::longinteger_object go;

	Elt = NEW_int(A->elt_size_in_int);
	H->group_order(go);

	int *elements;
	int nb_elements;

	Int_vec_scan(Elements_text, elements, nb_elements);


	string fname;

	fname = label + "_elements.tex";


	{
		ofstream fp(fname);
		miscellaneous::l1_interfaces::latex_interface L;
		L.head_easy(fp);

		int f_override_action = false;

		H->print_all_group_elements_tex(
				fp, //false,
				f_override_action, NULL);
		//H->print_all_group_elements_with_permutations_tex(fp);

		//Schreier.print_and_list_orbits_tex(fp);

		int *order_table;
		int i;


		int j;
		int *Elt1, *Elt2, *Elt3;

		Elt1 = NEW_int(A->elt_size_in_int);
		Elt2 = NEW_int(A->elt_size_in_int);
		Elt3 = NEW_int(A->elt_size_in_int);

		order_table = NEW_int(nb_elements * nb_elements);
		for (i = 0; i < nb_elements; i++) {

			H->element_unrank_lint(elements[i], Elt1);


			for (j = 0; j < nb_elements; j++) {

				H->element_unrank_lint(elements[j], Elt2);

				A->Group_element->element_mult(Elt1, Elt2, Elt3, 0);

				order_table[i * nb_elements + j] = A->Group_element->element_order(Elt3);

			}
		}
		FREE_int(Elt1);
		FREE_int(Elt2);
		FREE_int(Elt3);

		//latex_interface L;

		fp << "$$" << endl;
		L.print_integer_matrix_with_labels(
				fp, order_table,
				nb_elements, nb_elements, elements, elements,
				true /* f_tex */);
		fp << "$$" << endl;

		L.foot(fp);
	}

	FREE_int(elements);
	FREE_int(Elt);

	if (f_v) {
		cout << "any_group::order_of_products_of_elements_by_rank done" << endl;
	}
}

void any_group::save_elements_csv(
		std::string &fname, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::save_elements_csv" << endl;
	}


	Subgroup_sims->all_elements_save_csv(fname, verbose_level);

	if (f_v) {
		cout << "any_group::save_elements_csv done" << endl;
	}
}

void any_group::all_elements(
		data_structures_groups::vector_ge *&vec,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::all_elements" << endl;
	}

	if (f_v) {
		cout << "any_group::all_elements "
				"before Subgroup_sims->all_elements" << endl;
	}
	Subgroup_sims->all_elements(
			vec,
			verbose_level);
	if (f_v) {
		cout << "any_group::all_elements "
				"after Subgroup_sims->all_elements" << endl;
	}

	if (f_v) {
		cout << "any_group::all_elements done" << endl;
	}

}





void any_group::select_elements(
		long int *Index_of_elements, int nb_elements,
		data_structures_groups::vector_ge *&vec,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::select_elements" << endl;
	}

	if (f_v) {
		cout << "any_group::select_elements "
				"before Subgroup_sims->all_elements" << endl;
	}
	Subgroup_sims->select_elements(
			Index_of_elements, nb_elements,
			vec,
			verbose_level);
	if (f_v) {
		cout << "any_group::select_elements "
				"after Subgroup_sims->all_elements" << endl;
	}

	if (f_v) {
		cout << "any_group::select_elements done" << endl;
	}

}


void any_group::export_inversion_graphs(
		std::string &fname, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::export_inversion_graphs" << endl;
	}



	Subgroup_sims->all_elements_export_inversion_graphs(fname, verbose_level);

	if (f_v) {
		cout << "any_group::export_inversion_graphs done" << endl;
	}
}



void any_group::random_element_and_csv_file(
		std::string &elt_label, int verbose_level)
// uses the sims object Subgroup_sims. Does not create a new sims object.
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::random_element_and_csv_file" << endl;
	}

	actions::action *A1;

	A1 = A;

	groups::sims *H;

	//groups::strong_generators *SG;

	//SG = get_strong_generators();
	//H = SG->create_sims(verbose_level);

	H = Subgroup_sims;


	if (f_v) {
		//cout << "group order G = " << G->group_order_int() << endl;
		cout << "any_group::random_element_and_csv_file group order H = " << H->group_order_lint() << endl;
	}

	int *Elt;
	int *data;
	long int rk;
	int *the_path;
	int *tl;

	Elt = NEW_int(A1->elt_size_in_int);
	data = NEW_int(A1->make_element_size);
	the_path = NEW_int(A1->base_len());
	tl = NEW_int(A1->base_len());


	//H->random_element(Elt, 0 /* verbose_level */);
	H->random_element_with_documentation(
			Elt, rk, the_path,
			0 /* verbose_level */);


	string s_path;
	string s_tl;

	s_path = Int_vec_stringify(the_path, A1->base_len());

	int i;
	for (i = 0; i < A1->base_len(); i++) {

		tl[i] = A1->transversal_length_i(i);

	}

	s_tl = Int_vec_stringify(tl, A1->base_len());

	A1->Group_element->code_for_make_element(data, Elt);

	string s_perm;
	string s_cycle_type;

	int *cycles;
	int nb_cycles;
	int sign, ord;


	cycles = NEW_int(A1->degree);


	if (f_v) {

		cout << "any_group::random_element_and_csv_file Element :" << endl;
		A1->Group_element->element_print(Elt, cout);
		cout << endl;

		cout << "any_group::random_element_and_csv_file coded: ";
		Int_vec_print(cout, data, A1->make_element_size);
		cout << endl;
	}

	if (f_v) {
		cout << "any_group::random_element_and_csv_file Element as permutation:" << endl;


		A1->Group_element->element_print_as_permutation(Elt, cout);
		cout << endl;
	}

	int *perm;

	perm = NEW_int(A1->degree);

	A1->Group_element->compute_permutation(
			Elt,
			perm, 0 /*verbose_level*/);


	cout << "In list notation:" << endl;
	Int_vec_print(cout, perm, A1->degree);
	cout << endl;

	s_perm = Int_vec_stringify(perm, A1->degree);

	A1->Group_element->cycle_type(
			Elt,
			cycles, nb_cycles,
			0 /* verbose_level */);

	s_cycle_type = Int_vec_stringify(cycles, nb_cycles);


	sign = A1->Group_element->element_signum_of_permutation(
			Elt);

	ord = A1->Group_element->element_order(
			Elt);


	algebra::ring_theory::longinteger_object a;
	H->element_rank(a, Elt);

	if (f_v) {
		cout << "any_group::random_element_and_csv_file The rank of the element is " << a << endl;
	}


	std::string *Table;
	int nb_rows, nb_cols;

	nb_rows = 1;
	nb_cols = 9;


	Table = new std::string[nb_rows * nb_cols];


	std::string options;

	string s_elt, s_elt_coded;


	s_elt = A1->Group_element->element_stringify(Elt, options);

	s_elt_coded = Int_vec_stringify(data, A1->make_element_size);

	Table[0 * nb_cols + 0] = std::to_string(rk);
	Table[0 * nb_cols + 1] = "\"" + s_path + "\"";
	Table[0 * nb_cols + 2] = "\"" + s_tl + "\"";
	Table[0 * nb_cols + 3] = "\"" + s_elt + "\"";
	Table[0 * nb_cols + 4] = "\"" + s_elt_coded + "\"";
	Table[0 * nb_cols + 5] = "\"" + s_perm + "\"";
	Table[0 * nb_cols + 6] = "\"" + s_cycle_type + "\"";
	Table[0 * nb_cols + 7] = std::to_string(sign);
	Table[0 * nb_cols + 8] = std::to_string(ord);


	miscellaneous::orbiter_kernel_system::file_io Fio;
	string fname;

	fname = elt_label + ".csv";

	std::string headings1;


	headings1 = "Rk,Path,Tl,ElementLatex,ElementCoded,Perm,CycleType,Sign,Order";


	Fio.Csv_file_support->write_table_of_strings(
			fname,
			nb_rows, nb_cols, Table,
			headings1,
			verbose_level);


	if (f_v) {
		cout << "any_group::random_element_and_csv_file Written file " << fname << " of size " << Fio.file_size(fname) << endl;
	}

	delete [] Table;

	FREE_int(the_path);
	FREE_int(tl);
	FREE_int(Elt);
	//FREE_OBJECT(H);



	if (f_v) {
		cout << "any_group::random_element_and_csv_file done" << endl;
	}
}


void any_group::element_rank(
		std::string &elt_data, int verbose_level)
// uses the sims object Subgroup_sims. Does not create a new sims object.
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::element_rank" << endl;
	}

	actions::action *A1;

	A1 = A;

	groups::sims *H;

	//groups::strong_generators *SG;


	if (Subgroup_sims == NULL) {
		cout << "any_group::element_rank Subgroup_sims == NULL" << endl;
		exit(1);
	}

	//SG = get_strong_generators();

	//H = SG->create_sims(verbose_level); // bad!

	H = Subgroup_sims;

	if (f_v) {
		//cout << "group order G = " << G->group_order_int() << endl;
		cout << "any_group::element_rank group order H = " << H->group_order_lint() << endl;
	}

	if (f_v) {
		cout << "any_group::element_rank creating element " << elt_data << endl;
	}
	int *Elt;

	Elt = NEW_int(A1->elt_size_in_int);
	A1->Group_element->make_element_from_string(Elt, elt_data, 0);

	if (f_v) {
		cout << "any_group::element_rank Element :" << endl;
		A1->Group_element->element_print(Elt, cout);
		cout << endl;
	}

	algebra::ring_theory::longinteger_object a;
	H->element_rank(a, Elt);

	if (f_v) {
		cout << "any_group::element_rank The rank of the element is " << a << endl;
	}


	FREE_int(Elt);
	//FREE_OBJECT(H);



	if (f_v) {
		cout << "any_group::element_rank done" << endl;
	}
}

void any_group::element_unrank(
		std::string &rank_string, int verbose_level)
// uses the sims object Subgroup_sims. Does not create a new sims object.
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::element_unrank" << endl;
	}

	actions::action *A1;

	A1 = A;

	groups::sims *H;
	//groups::strong_generators *SG;

	//SG = get_strong_generators();

	if (Subgroup_sims == NULL) {
		cout << "any_group::element_unrank Subgroup_sims == NULL" << endl;
		exit(1);
	}


	//H = SG->create_sims(verbose_level);

	//cout << "group order G = " << G->group_order_int() << endl;

	H = Subgroup_sims;

	if (f_v) {
		cout << "any_group::element_unrank "
				"group order H = " << H->group_order_lint() << endl;
	}

	int *Elt;

	Elt = NEW_int(A1->elt_size_in_int);


	algebra::ring_theory::longinteger_object a;

	a.create_from_base_10_string(
			rank_string);

	if (f_v) {
		cout << "any_group::element_unrank "
				"Creating element of rank " << a << endl;
	}

	H->element_unrank(a, Elt);

	if (f_v) {
		cout << "Element :" << endl;
		A1->Group_element->element_print(Elt, cout);
		cout << endl;
	}


	FREE_int(Elt);
	//FREE_OBJECT(H);

	if (f_v) {
		cout << "any_group::element_unrank done" << endl;
	}
}

void any_group::element_unrank_STL_lint(
		std::vector<long int> &Ranks,
		data_structures_groups::vector_ge *&Elts,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::element_unrank_STL_lint" << endl;
	}

	actions::action *A1;

	A1 = A;

	groups::sims *Sims;

	Sims = Subgroup_sims;


	//cout << "group order G = " << G->group_order_int() << endl;
	if (f_v) {
		cout << "any_group::element_unrank_STL_lint "
				"group order Sims = " << Sims->group_order_lint() << endl;
	}

	int m;
	m = Ranks.size();

	Elts = NEW_OBJECT(data_structures_groups::vector_ge);

	Elts->init(A1, verbose_level);

	Elts->allocate(m, verbose_level);

	int h;

	for (h = 0; h < Ranks.size(); h++) {

		int *Elt;

		Elt = NEW_int(A1->elt_size_in_int);


		algebra::ring_theory::longinteger_object a;

		a.create(Ranks[h]);

		if (f_v) {
			cout << "any_group::element_unrank_STL_lint "
					"Creating element of rank " << a << endl;
		}

		Sims->element_unrank(a, Elt);

		if (f_v) {
			cout << "Element " << h << " / " << m << endl;
			A1->Group_element->element_print(Elt, cout);
			cout << endl;
		}

		A1->Group_element->element_move(Elt, Elts->ith(h), 0 /* verbose_level */);
		//A1->Group_element->element_code_for_make_element(
		//			Elt, Elt_data + h * n);




		FREE_int(Elt);
	}


	if (f_v) {
		cout << "any_group::element_unrank_STL_lint done" << endl;
	}
}





void any_group::automorphism_by_generator_images_save(
		int *Images, int m, int n,
		int *Perms, long int go,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::automorphism_by_generator_images_save" << endl;
	}


	int nb_r, nb_c;
	int ord;
	std::string *Table;
	std::string *Col_headings;

	nb_r = m;
	nb_c = 4;
	Table = new std::string [nb_r * nb_c];
	Col_headings = new std::string [nb_c];

	Col_headings[0] = "row";
	Col_headings[1] = "order";
	Col_headings[2] = "images";
	Col_headings[3] = "perm";

	int h;
	combinatorics::other_combinatorics::combinatorics_domain Combi;

	for (h = 0; h < go; h++) {
		Table[h * nb_c + 0] = std::to_string(h);
		ord = Combi.Permutations->perm_order(
				Perms + h * go, go);
		Table[h * nb_c + 1] = std::to_string(ord);
		Table[h * nb_c + 2] = "\"" + Int_vec_stringify(Images + h * n, n) + "\"";
		Table[h * nb_c + 3] = "\"" + Int_vec_stringify(Perms + h * go, go) + "\"";
	}

	miscellaneous::orbiter_kernel_system::file_io Fio;
	string fname;

	fname = label + "_elements.csv";

	Fio.Csv_file_support->write_table_of_strings_with_col_headings(
			fname,
			nb_r, nb_c, Table,
			Col_headings,
			verbose_level);

	if (f_v) {
		cout << "any_group::automorphism_by_generator_images_save "
				"Written file " << fname << " of size " << Fio.file_size(fname) << endl;
	}

	delete [] Col_headings;
	delete [] Table;

	if (f_v) {
		cout << "any_group::automorphism_by_generator_images_save done" << endl;
	}
}


void any_group::do_reverse_isomorphism_exterior_square(
		int f_lex_ordering,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	//int f_vv = (verbose_level >= 5);

	if (f_v) {
		cout << "any_group::do_reverse_isomorphism_exterior_square" << endl;
	}

	if (LG == NULL) {
		cout << "any_group::do_reverse_isomorphism_exterior_square LG == NULL" << endl;
	}


	if (LG->f_has_nice_gens) {
		if (f_v) {
			cout << "any_group::do_reverse_isomorphism_exterior_square "
					"nice generators are:" << endl;
			LG->nice_gens->print(cout);
		}
		LG->nice_gens->reverse_isomorphism_exterior_square(f_lex_ordering, verbose_level);
	}
	else {
		if (f_v) {
			cout << "any_group::do_reverse_isomorphism_exterior_square "
					"strong generators are:" << endl;
			LG->Strong_gens->print_generators_in_latex_individually(
					cout, verbose_level - 1);
		}
		LG->Strong_gens->reverse_isomorphism_exterior_square(f_lex_ordering, verbose_level);
	}

	if (f_v) {
		cout << "any_group::do_reverse_isomorphism_exterior_square done" << endl;
	}
}


void any_group::do_reverse_isomorphism_exterior_square_vector_ge(
		data_structures_groups::vector_ge *vec,
		int f_lex_ordering,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	//int f_vv = (verbose_level >= 5);

	if (f_v) {
		cout << "any_group::do_reverse_isomorphism_exterior_square_vector_ge" << endl;
	}

	if (f_v) {
		cout << "any_group::do_reverse_isomorphism_exterior_square_vector_ge "
				"before vec->reverse_isomorphism_exterior_square" << endl;
	}

	vec->reverse_isomorphism_exterior_square(f_lex_ordering, verbose_level);

	if (f_v) {
		cout << "any_group::do_reverse_isomorphism_exterior_square_vector_ge "
				"after vec->reverse_isomorphism_exterior_square" << endl;
	}

	if (f_v) {
		cout << "any_group::do_reverse_isomorphism_exterior_square_vector_ge done" << endl;
	}
}




groups::strong_generators *any_group::get_strong_generators()
{
	int f_v = false;
	groups::strong_generators *SG;

	if (Subgroup_gens) {
		if (f_v) {
			cout << "any_group::get_strong_generators using Subgroup_gens" << endl;
		}
		SG = Subgroup_gens;
	}
	else if (A->f_has_strong_generators) {
		if (f_v) {
			cout << "any_group::get_strong_generators "
					"using A_base->Strong_gens" << endl;
		}
		SG = A->Strong_gens;
	}
	else {
		cout << "any_group::get_strong_generators no generators to export" << endl;
		exit(1);
	}
	return SG;
}


groups::sims *any_group::get_sims()
{
	int f_v = false;
	groups::sims *S;

	if (Subgroup_sims) {
		if (f_v) {
			cout << "any_group::get_sims using Subgroup_sims" << endl;
		}
		S = Subgroup_sims;
	}
#if 0
	else if (A->f_has_strong_generators) {
		if (f_v) {
			cout << "any_group::get_strong_generators "
					"using A_base->Strong_gens" << endl;
		}
		SG = A->Strong_gens;
	}
#endif
	else {
		cout << "any_group::get_sims Subgroup_sims is not available" << endl;
		exit(1);
	}
	return S;
}


int any_group::is_subgroup_of(
		any_group *AG_secondary, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int ret = false;


	if (f_v) {
		cout << "any_group::is_subgroup_of" << endl;
	}

	//actions::action *A1;
	//actions::action *A2;

	//A1 = A;
	//A2 = AG_secondary->A;

	groups::strong_generators *Subgroup_gens1;
	groups::strong_generators *Subgroup_gens2;

	Subgroup_gens1 = Subgroup_gens;
	Subgroup_gens2 = AG_secondary->Subgroup_gens;

	groups::sims *S;

	S = Subgroup_gens2->create_sims(verbose_level);


	ret = Subgroup_gens1->test_if_subgroup(S, verbose_level);


	FREE_OBJECT(S);

	if (f_v) {
		cout << "any_group::is_subgroup_of done" << endl;
	}
	return ret;
}

void any_group::set_of_coset_representatives(
		any_group *AG_secondary,
		data_structures_groups::vector_ge *&coset_reps,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::set_of_coset_representatives" << endl;
	}

	groups::strong_generators *Subgroup_gens_G;
	groups::strong_generators *Subgroup_gens_H;

	Subgroup_gens_H = Subgroup_gens;
	// Subgroup_gens_H generates the small group

	Subgroup_gens_G = AG_secondary->Subgroup_gens;
	// Subgroup_gens_G generates the large group


	groups::group_theory_global Group_theory_global;

	if (f_v) {
		cout << "any_group::set_of_coset_representatives "
				"before Group_theory_global.set_of_coset_representatives" << endl;
	}
	Group_theory_global.set_of_coset_representatives(
			Subgroup_gens_H,
			Subgroup_gens_G,
			coset_reps,
			verbose_level);
	if (f_v) {
		cout << "any_group::set_of_coset_representatives "
				"after Group_theory_global.set_of_coset_representatives" << endl;
	}


	if (f_v) {
		cout << "any_group::set_of_coset_representatives done" << endl;
	}
}

void any_group::report_coset_reps(
		data_structures_groups::vector_ge *coset_reps,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::report_coset_reps" << endl;
	}



	string fname;

	fname = label + "_coset_reps.tex";


	{
		ofstream fp(fname);
		miscellaneous::l1_interfaces::latex_interface L;
		L.head_easy(fp);

		//H->print_all_group_elements_tex(fp);
		//H->print_all_group_elements_with_permutations_tex(fp);

		//Schreier.print_and_list_orbits_tex(fp);

		int i;

		for (i = 0; i < coset_reps->len; i++) {


			fp << "coset " << i << " / " << coset_reps->len << ":" << endl;

			fp << "$$" << endl;
			A->Group_element->element_print_latex(coset_reps->ith(i), fp);
			fp << "$$" << endl;


		}
		//latex_interface L;


		L.foot(fp);
	}

	if (f_v) {
		cout << "any_group::report_coset_reps done" << endl;
	}
}

void any_group::print_given_elements_tex(
		std::string &label_of_elements,
		data_structures_groups::vector_ge *Elements,
		int f_with_permutation,
		int f_with_fix_structure,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::print_given_elements_tex" << endl;
	}

	miscellaneous::orbiter_kernel_system::file_io Fio;



	algebra::ring_theory::longinteger_object go;



	string fname;

	fname = label_of_elements + "_elements.tex";


	{
		ofstream ost(fname);
		miscellaneous::l1_interfaces::latex_interface L;
		int i, ord;

		L.head_easy(ost);

		//H->print_all_group_elements_tex(fp, f_with_permutation, f_override_action, A_special);
		//H->print_all_group_elements_tree(fp);
		//H->print_all_group_elements_with_permutations_tex(fp);

		//Schreier.print_and_list_orbits_tex(fp);

		ost << "Action $" << label_tex << "$:\\\\" << endl;
		ost << endl;
		ost << "\\bigskip" << endl;
		ost << endl;

		for (i = 0; i < Elements->len; i++) {


			ord = A->Group_element->element_order(Elements->ith(i));

			ost << "Element " << setw(5) << i << " / "
					<< Elements->len << " of order " << ord << ":" << endl;

			//A->print_one_element_tex(ost, Elements->ith(i), f_with_permutation);

			ost << "$$" << endl;
			A->Group_element->element_print_latex(Elements->ith(i), ost);
			ost << "$$" << endl;



			Int_vec_print_bare_fully(ost, Elements->ith(i), A->make_element_size);
			ost << "\\\\" << endl;

			if (f_with_fix_structure) {
				int f;

				f = A->Group_element->count_fixed_points(
						Elements->ith(i), 0 /* verbose_level */);

				ost << "$f=" << f << "$\\\\" << endl;
			}
		}


		L.foot(ost);
	}
	cout << "Written file " << fname << " of size " << Fio.file_size(fname) << endl;


	if (f_v) {
		cout << "any_group::print_elements_tex done" << endl;
	}
}



// why is this here? it should be in action.

void any_group::apply_isomorphism_wedge_product_4to6(
		std::string &label_of_elements,
		data_structures_groups::vector_ge *vec_in,
		int verbose_level)
// called from algebra_global_with_action::element_processing
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::apply_isomorphism_wedge_product_4to6" << endl;
	}

	actions::action_global Action_global;

	Action_global.apply_isomorphism_wedge_product_4to6_and_write_file(
			vec_in->A /* *A_wedge */,
			vec_in,
			label_of_elements,
			verbose_level);

#if 0
	int *Elt_out;


	int elt_size_out;

	elt_size_out = 6 * 6 + 1;

	Elt_out = NEW_int(elt_size_out);



	string fname;

	fname = label_of_elements + "_wedge_4to6.csv";

	if (A->type_G != action_on_wedge_product_t) {
		cout << "any_group::apply_isomorphism_wedge_product_4to6 "
				"the action is not of wedge product type" << endl;
		exit(1);
	}


	data_structures_groups::vector_ge *vec_out;

	vec_out = NEW_OBJECT(data_structures_groups::vector_ge);


	vec_out->init(A, verbose_level); // ToDo problem because elt_size_in_int is too small!
	vec_out->allocate(vec_in->len, 0 /* verbose_level */);



	{
		int i;



		for (i = 0; i < vec_in->len; i++) {


			if (f_v) {
				cout << "any_group::apply_isomorphism_wedge_product_4to6 "
						"i=" << i << " / " << vec_in->len << endl;
			}


			induced_actions::action_on_wedge_product *AW = A->G.AW;



			//AW->create_induced_matrix(
			//		Elt, Elt_out, verbose_level);

			AW->F->Linear_algebra->wedge_product(
					vec_in->ith(i), Elt_out,
					AW->n, AW->wedge_dimension,
					0 /* verbose_level */);


			if (A->is_semilinear_matrix_group()) {
				Elt_out[6 * 6] = vec_in->ith(i)[4 * 4];
			}

			A->Group_element->make_element(
					vec_out->ith(i), Elt_out, 0 /* verbose_level */);


		}

	}

	miscellaneous::orbiter_kernel_system::file_io Fio;

	vec_out->save_csv(
			fname, verbose_level - 1);

	if (f_v) {
		cout << "any_group::apply_isomorphism_wedge_product_4to6 "
				"Written file " << fname << " of size "
					<< Fio.file_size(fname) << endl;
	}


	FREE_int(Elt_out);
	FREE_OBJECT(vec_out);

#endif


	if (f_v) {
		cout << "any_group::apply_isomorphism_wedge_product_4to6 done" << endl;
	}
}

void any_group::order_of_products_of_pairs(
		std::string &label_of_elements,
		data_structures_groups::vector_ge *Elements,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::order_of_products_of_pairs" << endl;
	}





	int *Elt3;
	int *Order_table;
	algebra::ring_theory::longinteger_object go;

	Elt3 = NEW_int(A->elt_size_in_int);


	int nb_elements;

	nb_elements = Elements->len;

	Order_table = NEW_int(nb_elements * nb_elements);


	string fname;

	fname = label_of_elements + "_order_of_products_of_pairs.csv";


	{
		int i, j;



		for (i = 0; i < nb_elements; i++) {


			for (j = 0; j < nb_elements; j++) {


				A->Group_element->element_mult(
						Elements->ith(i), Elements->ith(j), Elt3, 0);

				Order_table[i * nb_elements + j] = A->Group_element->element_order(
						Elt3);


			}
		}


	}


	miscellaneous::orbiter_kernel_system::file_io Fio;

	Fio.Csv_file_support->int_matrix_write_csv(
			fname, Order_table, nb_elements, nb_elements);

	if (f_v) {
		cout << "any_group::order_of_products_of_pairs "
				"Written file " << fname << " of size "
					<< Fio.file_size(fname) << endl;
	}


	FREE_int(Elt3);
	FREE_int(Order_table);



	if (f_v) {
		cout << "any_group::order_of_products_of_pairs done" << endl;
	}
}

#if 0
void any_group::products_of_pairs(
		data_structures_groups::vector_ge *Elements,
		data_structures_groups::vector_ge *&Products,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::order_of_products_of_pairs" << endl;
	}




	int nb_elements;

	nb_elements = Elements->len;


	Products = NEW_OBJECT(data_structures_groups::vector_ge);

	Products->init(A, verbose_level);

	Products->allocate(nb_elements * nb_elements, 0 /* verbose_level */);


	int i, j;



	for (i = 0; i < nb_elements; i++) {


		for (j = 0; j < nb_elements; j++) {


			A->Group_element->element_mult(
					Elements->ith(i),
					Elements->ith(j),
					Products->ith(i * nb_elements + j), 0);


		}
	}



	if (f_v) {
		cout << "any_group::order_of_products_of_pairs done" << endl;
	}
}
#endif




void any_group::conjugate_and_write_to_file(
		std::string &label_of_elements,
		std::string &conjugate_data,
		data_structures_groups::vector_ge *Elements,
		int verbose_level)

{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::conjugate_and_write_to_file" << endl;
	}


	miscellaneous::orbiter_kernel_system::file_io Fio;



	int *S;
	int *Sv;
	int *Elt1;
	int *Elt2;
	int *Elt3;
	int *Output_table;
	algebra::ring_theory::longinteger_object go;

	S = NEW_int(A->elt_size_in_int);
	Sv = NEW_int(A->elt_size_in_int);
	Elt2 = NEW_int(A->elt_size_in_int);
	Elt3 = NEW_int(A->elt_size_in_int);


	int nb_elements;

	nb_elements = Elements->len;

	Output_table = NEW_int(nb_elements * A->make_element_size);

	A->Group_element->make_element_from_string(
			S, conjugate_data, verbose_level);

	A->Group_element->element_invert(S, Sv, verbose_level);

	string fname;

	fname = label_of_elements + "_conjugate.csv";


	{
		int i;



		for (i = 0; i < nb_elements; i++) {

			Elt1 = Elements->ith(i);

			A->Group_element->element_mult(Sv, Elt1, Elt2, 0);
			A->Group_element->element_mult(Elt2, S, Elt3, 0);

			A->Group_element->code_for_make_element(
					Output_table + i * A->make_element_size, Elt3);



		}


	}

	Fio.Csv_file_support->int_matrix_write_csv(
			fname, Output_table, nb_elements, A->make_element_size);

	if (f_v) {
		cout << "any_group::conjugate_and_write_to_file "
				"Written file " << fname << " of size "
					<< Fio.file_size(fname) << endl;
	}


	FREE_int(S);
	FREE_int(Sv);
	FREE_int(Elt2);
	FREE_int(Elt3);
	FREE_int(Output_table);



	if (f_v) {
		cout << "any_group::conjugate_and_write_to_file done" << endl;
	}
}


void any_group::subgroup_lattice_compute(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::subgroup_lattice_compute" << endl;
	}

	Subgroup_lattice = NEW_OBJECT(groups::subgroup_lattice);

#if 0
	groups::strong_generators *SG;

	SG = NEW_OBJECT(groups::strong_generators);
	if (f_v) {
		cout << "any_group::subgroup_lattice_compute before init_from_sims" << endl;
	}
	SG->init_from_sims(Subgroup_sims, verbose_level);
	if (f_v) {
		cout << "any_group::subgroup_lattice_compute after init_from_sims" << endl;
	}
#endif


	if (f_v) {
		cout << "any_group::subgroup_lattice_compute "
				"before Subgroup_lattice->init" << endl;
	}
	Subgroup_lattice->init(
			A_base, Subgroup_sims,
			label,
			label_tex,
			Subgroup_gens,
			verbose_level - 1);
	if (f_v) {
		cout << "any_group::subgroup_lattice_compute "
				"after Subgroup_lattice->init" << endl;
	}


	if (f_v) {
		cout << "any_group::subgroup_lattice_compute "
				"before Subgroup_lattice->compute" << endl;
	}
	Subgroup_lattice->compute(verbose_level - 1);
	if (f_v) {
		cout << "any_group::subgroup_lattice_compute "
				"after Subgroup_lattice->compute" << endl;
	}
	std::string fname2;

	fname2 = Subgroup_lattice->label_txt + "_subgroup_lattice.csv";


	if (f_v) {
		cout << "any_group::subgroup_lattice_compute "
				"before Subgroup_lattice->save_csv" << endl;
	}
	Subgroup_lattice->save_csv(fname2, verbose_level - 1);

	//FREE_OBJECT(Subgroup_lattice);
	f_has_subgroup_lattice = true;

	if (f_v) {
		cout << "any_group::subgroup_lattice_compute done" << endl;
	}
}

void any_group::subgroup_lattice_load(
		std::string &fname,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::subgroup_lattice_load" << endl;
	}


	Subgroup_lattice = NEW_OBJECT(groups::subgroup_lattice);


	if (f_v) {
		cout << "any_group::subgroup_lattice_load "
				"before Subgroup_lattice->init" << endl;
	}
	Subgroup_lattice->init(
			A_base, Subgroup_sims,
			label,
			label_tex,
			Subgroup_gens,
			verbose_level - 1);
	if (f_v) {
		cout << "any_group::subgroup_lattice_load "
				"after Subgroup_lattice->init" << endl;
	}


	if (f_v) {
		cout << "any_group::subgroup_lattice_load "
				"before Subgroup_lattice->load_csv" << endl;
	}
	Subgroup_lattice->load_csv(fname, verbose_level - 1);
	if (f_v) {
		cout << "any_group::subgroup_lattice_load "
				"after Subgroup_lattice->load_csv" << endl;
	}


	if (f_v) {
		cout << "any_group::subgroup_lattice_load "
				"before Subgroup_lattice->conjugacy_classes" << endl;
	}
	Subgroup_lattice->conjugacy_classes(verbose_level);
	if (f_v) {
		cout << "any_group::subgroup_lattice_load "
				"after Subgroup_lattice->conjugacy_classes" << endl;
	}

	std::string fname2;

	fname2 = Subgroup_lattice->label_txt + "_subgroup_lattice_with_conj_classes.csv";

	if (f_v) {
		cout << "any_group::subgroup_lattice_load "
				"before Subgroup_lattice->save_csv" << endl;
	}
	Subgroup_lattice->save_csv(fname2, verbose_level - 1);
	if (f_v) {
		cout << "any_group::subgroup_lattice_load "
				"after Subgroup_lattice->save_csv" << endl;
	}

	if (f_v) {
		cout << "any_group::subgroup_lattice_load "
				"Subgroup_lattice:" << endl;
		Subgroup_lattice->print();
	}

	fname2 = Subgroup_lattice->label_txt + "_subgroup_lattice_with_conj_classes_reordered.csv";

	if (f_v) {
		cout << "any_group::subgroup_lattice_load "
				"before Subgroup_lattice->save_rearranged_by_orbits_csv" << endl;
	}
	Subgroup_lattice->save_rearranged_by_orbits_csv(
			fname2,
			verbose_level - 1);
	if (f_v) {
		cout << "any_group::subgroup_lattice_load "
				"after Subgroup_lattice->save_rearranged_by_orbits_csv" << endl;
	}


	if (f_v) {
		cout << "any_group::subgroup_lattice_load "
				"before Subgroup_lattice->do_export_csv" << endl;
	}
	Subgroup_lattice->do_export_csv(
			verbose_level);
	if (f_v) {
		cout << "any_group::subgroup_lattice_load "
				"after Subgroup_lattice->do_export_csv" << endl;
	}


#if 0
	if (f_v) {
		cout << "any_group::subgroup_lattice_load "
				"before Subgroup_lattice->save_csv" << endl;
	}
	Subgroup_lattice->save_csv(verbose_level - 1);
#endif

	f_has_subgroup_lattice = true;
	//FREE_OBJECT(Subgroup_lattice);

	if (f_v) {
		cout << "any_group::subgroup_lattice_load done" << endl;
	}
}

void any_group::subgroup_lattice_draw(
		miscellaneous::graphics::draw_options *Draw_options,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::subgroup_lattice_draw" << endl;
	}

	if (!f_has_subgroup_lattice) {
		cout << "any_group::subgroup_lattice_draw subgroup lattice is not available" << endl;
		exit(1);
	}

	combinatorics::graph_theory::layered_graph *LG;

	if (f_v) {
		cout << "any_group::subgroup_lattice_draw "
				"before Subgroup_lattice->create_drawing" << endl;
	}
	Subgroup_lattice->create_drawing(
			LG,
			verbose_level - 1);
	if (f_v) {
		cout << "any_group::subgroup_lattice_draw "
				"after Subgroup_lattice->create_drawing" << endl;
	}


	//graphics::layered_graph_draw_options *Draw_options;

	//LG_Draw_options = orbiter_kernel_system::Orbiter->draw_options;


	std::string fname_base, fname_layered_graph;

	fname_base = Subgroup_lattice->label_txt + "_drawing";
	fname_layered_graph = fname_base + ".layered_graph";

	LG->write_file(fname_layered_graph, verbose_level);
	LG->draw_with_options(
			fname_base,
			Draw_options,
			verbose_level);


	FREE_OBJECT(LG);

	if (f_v) {
		cout << "any_group::subgroup_lattice_draw done" << endl;
	}
}



void any_group::subgroup_lattice_draw_by_orbits(
		miscellaneous::graphics::draw_options *Draw_options,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::subgroup_lattice_draw_by_orbits" << endl;
	}

	if (!f_has_subgroup_lattice) {
		cout << "any_group::subgroup_lattice_draw_by_orbits subgroup lattice is not available" << endl;
		exit(1);
	}

	combinatorics::graph_theory::layered_graph *LG;

	if (f_v) {
		cout << "any_group::subgroup_lattice_draw_by_orbits "
				"before Subgroup_lattice->create_drawing_by_orbits" << endl;
	}
	Subgroup_lattice->create_drawing_by_orbits(
			LG,
			verbose_level - 1);
	if (f_v) {
		cout << "any_group::subgroup_lattice_draw_by_orbits "
				"after Subgroup_lattice->create_drawing_by_orbits" << endl;
	}


	//graphics::layered_graph_draw_options *LG_Draw_options;

	//LG_Draw_options = orbiter_kernel_system::Orbiter->draw_options;


	std::string fname_base, fname_layered_graph;

	fname_base = Subgroup_lattice->label_txt + "_drawing_by_orbits";
	fname_layered_graph = fname_base + ".layered_graph";

	LG->write_file(fname_layered_graph, verbose_level);
	LG->draw_with_options(
			fname_base, Draw_options,
			verbose_level);


	FREE_OBJECT(LG);

	if (f_v) {
		cout << "any_group::subgroup_lattice_draw_by_orbits done" << endl;
	}
}


void any_group::subgroup_lattice_intersection_orbit_orbit(
		int orbit1, int orbit2,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::subgroup_lattice_intersection_orbit_orbit" << endl;
	}

	if (!f_has_subgroup_lattice) {
		cout << "any_group::subgroup_lattice_intersection_orbit_orbit "
				"subgroup lattice is not available" << endl;
		exit(1);
	}

	int *intersection_matrix;
	int len1, len2;
	// intersection_matrix[len1 * len2]

	if (f_v) {
		cout << "any_group::subgroup_lattice_intersection_orbit_orbit "
				"before Subgroup_lattice->intersection_orbit_orbit" << endl;
	}
	Subgroup_lattice->intersection_orbit_orbit(
			orbit1, orbit2,
			intersection_matrix,
			len1, len2,
			verbose_level);
	if (f_v) {
		cout << "any_group::subgroup_lattice_intersection_orbit_orbit "
				"after Subgroup_lattice->intersection_orbit_orbit" << endl;
	}

	if (f_v) {
		cout << "subgroup_lattice_intersection_orbit_orbit intersection_matrix=" << endl;
		Int_matrix_print(intersection_matrix, len1, len2);
	}

	if (f_v) {
		cout << "any_group::subgroup_lattice_intersection_orbit_orbit done" << endl;
	}
}


void any_group::subgroup_lattice_find_overgroup_in_orbit(
		int orbit_global1, int group1, int orbit_global2,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::subgroup_lattice_find_overgroup_in_orbit" << endl;
	}

	if (!f_has_subgroup_lattice) {
		cout << "any_group::subgroup_lattice_find_overgroup_in_orbit "
				"subgroup lattice is not available" << endl;
		exit(1);
	}

	int layer1, orb_local1;
	int layer2, orb_local2, group2;

	Subgroup_lattice->orb_global_to_orb_local(
			orbit_global1, layer1, orb_local1,
			verbose_level - 2);

	Subgroup_lattice->orb_global_to_orb_local(
			orbit_global2, layer2, orb_local2,
			verbose_level - 2);

	if (f_v) {
		cout << "any_group::subgroup_lattice_find_overgroup_in_orbit "
				"orbit_global1 = " << orbit_global1 << " = (" << layer1 << "," << orb_local1 << ")" << endl;
		cout << "any_group::subgroup_lattice_find_overgroup_in_orbit "
				"orbit_global2 = " << orbit_global2 << " = (" << layer2 << "," << orb_local2 << ")" << endl;
	}

	if (f_v) {
		cout << "any_group::subgroup_lattice_find_overgroup_in_orbit "
				"before Subgroup_lattice->find_overgroup_in_orbit" << endl;
	}

	Subgroup_lattice->find_overgroup_in_orbit(
			layer1, orb_local1, group1,
			layer2, orb_local2, group2,
			verbose_level);

	if (f_v) {
		cout << "any_group::subgroup_lattice_find_overgroup_in_orbit "
				"after Subgroup_lattice->find_overgroup_in_orbit" << endl;
	}

	if (f_v) {
		cout << "any_group::subgroup_lattice_find_overgroup_in_orbit "
				"group2=" << group2 << endl;
	}

	if (f_v) {
		cout << "any_group::subgroup_lattice_find_overgroup_in_orbit done" << endl;
	}
}


void any_group::subgroup_lattice_create_flag_transitive_geometry_with_partition(
		int P_orbit_global,
		int Q_orbit_global,
		int R_orbit_global,
		int R_group,
		int intersection_size,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::subgroup_lattice_create_flag_transitive_geometry_with_partition" << endl;
	}

	if (!f_has_subgroup_lattice) {
		cout << "any_group::subgroup_lattice_create_flag_transitive_geometry_with_partition "
				"subgroup lattice is not available" << endl;
		exit(1);
	}

	int P_layer, P_orb_local;
	int Q_layer, Q_orb_local;
	int R_layer, R_orb_local;

	Subgroup_lattice->orb_global_to_orb_local(
			P_orbit_global, P_layer, P_orb_local,
			verbose_level - 2);
	Subgroup_lattice->orb_global_to_orb_local(
			Q_orbit_global, Q_layer, Q_orb_local,
			verbose_level - 2);
	Subgroup_lattice->orb_global_to_orb_local(
			R_orbit_global, R_layer, R_orb_local,
			verbose_level - 2);

	if (f_v) {
		cout << "any_group::subgroup_lattice_create_flag_transitive_geometry_with_partition "
				"P_orbit_global = " << P_orbit_global << " = (" << P_layer << "," << P_orb_local << ")" << endl;
		cout << "any_group::subgroup_lattice_create_flag_transitive_geometry_with_partition "
				"Q_orbit_global = " << Q_orbit_global << " = (" << Q_layer << "," << Q_orb_local << ")" << endl;
		cout << "any_group::subgroup_lattice_create_flag_transitive_geometry_with_partition "
				"R_orbit_global = " << R_orbit_global << " = (" << R_layer << "," << R_orb_local << ")" << endl;
		cout << "any_group::subgroup_lattice_create_flag_transitive_geometry_with_partition "
				"R_group = " << R_group << endl;
		cout << "any_group::subgroup_lattice_create_flag_transitive_geometry_with_partition "
				"intersection_size = " << intersection_size << endl;
	}




	int *intersection_matrix;
	int nb_r, nb_c;


	if (f_v) {
		cout << "any_group::subgroup_lattice_create_flag_transitive_geometry_with_partition "
				"before Subgroup_lattice->create_flag_transitive_geometry_with_partition" << endl;
	}

	Subgroup_lattice->create_flag_transitive_geometry_with_partition(
			P_layer, P_orb_local,
			Q_layer, Q_orb_local,
			R_layer, R_orb_local, R_group,
			intersection_size,
			intersection_matrix,
			nb_r, nb_c,
			verbose_level);

	if (f_v) {
		cout << "any_group::subgroup_lattice_create_flag_transitive_geometry_with_partition "
				"after Subgroup_lattice->create_flag_transitive_geometry_with_partition" << endl;
	}

	if (f_v) {
		cout << "any_group::subgroup_lattice_create_flag_transitive_geometry_with_partition intersection_matrix=" << endl;
		Int_matrix_print_comma_separated(intersection_matrix, nb_r, nb_c);
	}

	int *intersection_matrix_t;
	int i, j;

	intersection_matrix_t = NEW_int(nb_c * nb_r);
	for (i = 0; i < nb_c; i++) {
		for (j = 0; j < nb_r; j++) {
			intersection_matrix_t[i * nb_r + j] = intersection_matrix[j * nb_c + i];
		}
	}


	cout << "flags: " << endl;
	for (i = 0; i < nb_r; i++) {
		for (j = 0; j < nb_c; j++) {
			if (intersection_matrix[i * nb_c + j]) {
				cout << i * nb_c + j << ", ";
			}
		}
	}
	cout << endl;

	cout << "Table of all group elements:" << endl;
	Subgroup_sims->print_all_group_elements_as_permutations();

#if 0
	string fname;
	string title;
	string author, extra_praeamble;

	title = "The elements of the group $" + label_tex + "$";
	author = "";

	fname = label + "_elements.tex";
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
			cout << "any_group::subgroup_lattice_create_flag_transitive_geometry_with_partition before Subgroup_sims->report_all_group_elements" << endl;
		}



		Subgroup_sims->report_all_group_elements(
			ost, 0 /* verbose_level */);


		if (f_v) {
			cout << "any_group::subgroup_lattice_create_flag_transitive_geometry_with_partition after Subgroup_sims->report_all_group_elements" << endl;
		}


		L.foot(ost);

	}
	miscellaneous::orbiter_kernel_system::file_io Fio;

	cout << "written file " << fname << " of size "
			<< Fio.file_size(fname) << endl;
#endif


	if (f_v) {
		cout << "any_group::subgroup_lattice_create_flag_transitive_geometry_with_partition "
				"before Subgroup_sims->report_all_group_elements_to_file" << endl;
	}

	Subgroup_sims->report_all_group_elements_to_file(
			label, label_tex,
			verbose_level);

	if (f_v) {
		cout << "any_group::subgroup_lattice_create_flag_transitive_geometry_with_partition "
				"after Subgroup_sims->report_all_group_elements_to_file" << endl;
	}



	if (f_v) {
		cout << "any_group::subgroup_lattice_create_flag_transitive_geometry_with_partition intersection_matrix transposed=" << endl;
		Int_matrix_print_comma_separated(intersection_matrix_t, nb_c, nb_r);
	}


	FREE_int(intersection_matrix);
	FREE_int(intersection_matrix_t);

	if (f_v) {
		cout << "any_group::subgroup_lattice_create_flag_transitive_geometry_with_partition done" << endl;
	}
}



void any_group::subgroup_lattice_create_coset_geometry(
		int P_orb_global, int P_group,
		int Q_orb_global, int Q_group,
		int intersection_size,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::subgroup_lattice_create_coset_geometry" << endl;
	}

	if (!f_has_subgroup_lattice) {
		cout << "any_group::subgroup_lattice_create_coset_geometry "
				"subgroup lattice is not available" << endl;
		exit(1);
	}


	if (f_v) {
		cout << "any_group::subgroup_lattice_create_coset_geometry "
				"P_orbit_global = " << P_orb_global << endl;
		cout << "any_group::subgroup_lattice_create_coset_geometry "
				"P_group = " << P_group << endl;
		cout << "any_group::subgroup_lattice_create_coset_geometry "
				"Q_orbit_global = " << Q_orb_global << endl;
		cout << "any_group::subgroup_lattice_create_coset_geometry "
				"Q_group = " << Q_group << endl;
	}

	int *intersection_matrix;
	int nb_r, nb_c;


	if (f_v) {
		cout << "any_group::subgroup_lattice_create_coset_geometry "
				"before Subgroup_lattice->create_coset_geometry" << endl;
	}

	Subgroup_lattice->create_coset_geometry(
			P_orb_global, P_group,
			Q_orb_global, Q_group,
			intersection_size,
			intersection_matrix,
			nb_r, nb_c,
			verbose_level);

	if (f_v) {
		cout << "any_group::subgroup_lattice_create_coset_geometry "
				"after Subgroup_lattice->create_coset_geometry" << endl;
	}

	if (f_v) {
		cout << "any_group::subgroup_lattice_create_coset_geometry intersection_matrix=" << endl;
		Int_matrix_print_comma_separated(intersection_matrix, nb_r, nb_c);
	}

#if 1
	int *intersection_matrix_t;
	int i, j;

	intersection_matrix_t = NEW_int(nb_c * nb_r);
	for (i = 0; i < nb_c; i++) {
		for (j = 0; j < nb_r; j++) {
			intersection_matrix_t[i * nb_r + j] = intersection_matrix[j * nb_c + i];
		}
	}


	cout << "incidences:" << endl;
	for (i = 0; i < nb_c; i++) {
		for (j = 0; j < nb_r; j++) {
			if (intersection_matrix_t[i * nb_r + j]) {
				cout << i * nb_r + j << " ";
			}
		}
	}
	cout << endl;

	if (f_v) {
		cout << "any_group::subgroup_lattice_create_coset_geometry intersection_matrix transposed=" << endl;
		Int_matrix_print_comma_separated(intersection_matrix_t, nb_c, nb_r);
	}
	FREE_int(intersection_matrix_t);
#endif

	FREE_int(intersection_matrix);

	if (f_v) {
		cout << "any_group::subgroup_lattice_create_coset_geometry done" << endl;
	}
}







void any_group::print()
{
	cout << "any_group: " << label << " : " << label_tex << endl;
	cout << "A_base:" << endl;
	A_base->print_info();
	cout << "A:" << endl;
	A->print_info();
}

void any_group::get_conjugacy_classes_of_elements(
		groups::sims *Sims,
		interfaces::conjugacy_classes_and_normalizers *&class_data,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::get_conjugacy_classes_of_elements" << endl;
	}

	if (f_v) {
		cout << "any_group::get_conjugacy_classes_of_elements A = " << A->label << endl;
		cout << "any_group::get_conjugacy_classes_of_elements A_base = " << A_base->label << endl;
	}


	if (Subgroup_gens == NULL) {
		cout << "any_group::get_conjugacy_classes_of_elements Subgroup_gens == NULL" << endl;
		exit(1);
	}

	//groups::sims *Sims;
	//interfaces::conjugacy_classes_and_normalizers *class_data;

	//Sims = Subgroup_gens->create_sims(verbose_level);

	interfaces::magma_interface Magma;

	if (f_v) {
		cout << "any_group::get_conjugacy_classes_of_elements "
				"before Magma.get_conjugacy_classes_and_normalizers" << endl;
	}
	Magma.get_conjugacy_classes_and_normalizers(
		A_base,  // this used to be A here; ToDo
		//A,  // this used to be A here; ToDo
			Sims,
			label, label_tex,
			class_data,
			verbose_level);
	if (f_v) {
		cout << "any_group::get_conjugacy_classes_of_elements "
				"after Magma.get_conjugacy_classes_and_normalizers" << endl;
	}

#if 0
	if (f_v) {
		cout << "any_group::get_conjugacy_classes_of_elements "
				"before class_data->report" << endl;
	}
	class_data->report(
			Sims,
			label_tex,
			verbose_level - 1);
	if (f_v) {
		cout << "any_group::get_conjugacy_classes_of_elements "
				"after class_data->report" << endl;
	}

	if (f_v) {
		cout << "any_group::get_conjugacy_classes_of_elements "
				"before class_data->export_csv" << endl;
	}
	class_data->export_csv(
			Sims,
			verbose_level);
	if (f_v) {
		cout << "any_group::get_conjugacy_classes_of_elements "
				"after class_data->export_csv" << endl;
	}


	FREE_OBJECT(class_data);
#endif



	//FREE_OBJECT(Sims);


	if (f_v) {
		cout << "any_group::get_conjugacy_classes_of_elements done" << endl;
	}
}

#if 0
void any_group::subgroup_lattice_magma(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::subgroup_lattice_magma" << endl;
		cout << "any_group::subgroup_lattice_magma label = " << label << endl;
		cout << "any_group::subgroup_lattice_magma label_tex = " << label_tex << endl;
	}



	if (Subgroup_gens == NULL) {
		cout << "any_group::subgroup_lattice_magma Subgroup_gens == NULL" << endl;
		exit(1);
	}

	groups::sims *Sims;

	Sims = Subgroup_gens->create_sims(verbose_level);

	interfaces::magma_interface Magma;


	if (f_v) {
		cout << "any_group::subgroup_lattice_magma "
				"before Magma.get_subgroup_lattice" << endl;
	}

	Magma.get_subgroup_lattice(
			A, Sims,
			label, label_tex,
			class_data,
			verbose_level);

	if (f_v) {
		cout << "any_group::subgroup_lattice_magma "
				"after Magma.get_subgroup_lattice" << endl;
	}

	f_has_class_data = true;

	if (f_v) {
		cout << "any_group::subgroup_lattice_magma "
				"before class_data->report" << endl;
	}
	class_data->report(
			Sims,
			label,
			label_tex,
			verbose_level - 1);
	if (f_v) {
		cout << "any_group::subgroup_lattice_magma "
				"after class_data->report" << endl;
	}

	if (f_v) {
		cout << "any_group::subgroup_lattice_magma "
				"before class_data->export_csv" << endl;
	}
	class_data->export_csv(
			Sims,
			verbose_level);
	if (f_v) {
		cout << "any_group::subgroup_lattice_magma "
				"after class_data->export_csv" << endl;
	}


	FREE_OBJECT(Sims);


	if (f_v) {
		cout << "any_group::subgroup_lattice_magma done" << endl;
	}
}
#endif


void any_group::get_subgroup_lattice(
		groups::sims *Sims,
		interfaces::conjugacy_classes_of_subgroups *&class_data,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::get_subgroup_lattice" << endl;
	}



	if (Subgroup_gens == NULL) {
		cout << "any_group::get_subgroup_lattice Subgroup_gens == NULL" << endl;
		exit(1);
	}


	//Sims = Subgroup_sims;

	//Sims = Subgroup_gens->create_sims(verbose_level);

	interfaces::magma_interface Magma;


	if (f_v) {
		cout << "any_group::get_subgroup_lattice "
				"before Magma.get_subgroup_lattice" << endl;
	}

	Magma.get_subgroup_lattice(
			A, Sims,
			label, label_tex,
			class_data,
			verbose_level);

	if (f_v) {
		cout << "any_group::get_subgroup_lattice "
				"after Magma.get_subgroup_lattice" << endl;
	}

	f_has_class_data = true;




	//FREE_OBJECT(Sims);


	if (f_v) {
		cout << "any_group::get_subgroup_lattice done" << endl;
	}
}


#if 0
void any_group::find_standard_generators(
		int order_a,
		int order_b,
		int order_ab,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::find_standard_generators" << endl;
	}
#if 0
	if (!Any_group->f_linear_group) {
		cout << "any_group_linear::find_standard_generators !Any_group->f_linear_group" << endl;
		exit(1);
	}
#endif

	algebra_global_with_action Algebra;

	Algebra.find_standard_generators(
			this,
			A, A,
			order_a, order_b, order_ab, verbose_level);

	if (f_v) {
		cout << "any_group::find_standard_generators done" << endl;
	}

}

void any_group::search_element_of_order(
		int order, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::search_element_of_order" << endl;
	}
	algebra_global_with_action Algebra;

	Algebra.search_element_of_order(this,
			A, A,
			order, verbose_level);

	if (f_v) {
		cout << "any_group::search_element_of_order done" << endl;
	}
}
#endif


void any_group::get_generators(
		data_structures_groups::vector_ge *&gens,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::get_generators" << endl;
	}



	if (f_v) {
		cout << "any_group::get_generators "
				"before Subgroup_gens->gens->copy" << endl;
	}
	Subgroup_gens->gens->copy(gens, verbose_level);
	if (f_v) {
		cout << "any_group::get_generators "
				"after Subgroup_gens->gens->copy" << endl;
	}


	if (f_v) {
		cout << "any_group::get_generators done" << endl;
	}
}

void any_group::get_elements(
		data_structures_groups::vector_ge *&elements,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::get_elements" << endl;
	}

	long int go;

	go = Subgroup_gens->group_order_as_lint();

	elements = NEW_OBJECT(data_structures_groups::vector_ge);
	elements->null();
	elements->init(A, verbose_level);
	if (f_v) {
		cout << "any_group::get_elements "
				"before vector_copy->allocate" << endl;
	}
	elements->allocate(go, verbose_level);
	if (f_v) {
		cout << "any_group::get_elements before loop" << endl;
	}

	long int i;

	for (i = 0; i < go; i++) {
		Subgroup_sims->element_unrank_lint(i, elements->ith(i));
	}

	if (f_v) {
		cout << "any_group::get_elements after loop" << endl;
	}


	if (f_v) {
		cout << "any_group::get_elements done" << endl;
	}
}

void any_group::test_associative_law(
		int nb_tests,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::test_associative_law" << endl;
	}





	int *Elt1, *Elt2, *Elt3;
	int *Elt12;
	int *Elt12_3;
	int *Elt23;
	int *Elt1_23;

	Elt1 = NEW_int(A->elt_size_in_int);
	Elt2 = NEW_int(A->elt_size_in_int);
	Elt3 = NEW_int(A->elt_size_in_int);
	Elt12 = NEW_int(A->elt_size_in_int);
	Elt12_3 = NEW_int(A->elt_size_in_int);
	Elt23 = NEW_int(A->elt_size_in_int);
	Elt1_23 = NEW_int(A->elt_size_in_int);

	groups::sims *H;

	if (Subgroup_sims == NULL) {
		cout << "any_group::test_associative_law Subgroup_sims == NULL" << endl;
		exit(1);
	}


	H = Subgroup_sims;

	if (f_v) {
		cout << "any_group::test_associative_law "
				"group order H = " << H->group_order_lint() << endl;
	}




	//string fname;

	//fname = A->label + "_test_associative.csv";


	{
		int i, j, k;
		int ret;



		for (i = 0; i < nb_tests; i++) {


			H->random_element(
					Elt1, 0 /* verbose_level */);


			for (j = 0; j < nb_tests; j++) {


				H->random_element(
						Elt2, 0 /* verbose_level */);

				for (k = 0; k < nb_tests; k++) {


					H->random_element(
							Elt3, 0 /* verbose_level */);


					A->Group_element->element_mult(
							Elt1, Elt2, Elt12, 0);
					A->Group_element->element_mult(
							Elt12, Elt3, Elt12_3, 0);

					A->Group_element->element_mult(
							Elt2, Elt3, Elt23, 0);
					A->Group_element->element_mult(
							Elt1, Elt23, Elt1_23, 0);


					ret = A->Group_element->compare_using_list_of_images(
							Elt12_3, Elt1_23, verbose_level);

					if (ret == false) {
						cout << "error, not associative" << endl;

						cout << "Elt1=" << endl;
						A->Group_element->print_quick(
								cout, Elt1);
						cout << endl;

						cout << "Elt2=" << endl;
						A->Group_element->print_quick(
								cout, Elt2);
						cout << endl;

						cout << "Elt3=" << endl;
						A->Group_element->print_quick(
								cout, Elt3);
						cout << endl;

						cout << "Elt12=" << endl;
						A->Group_element->print_quick(
								cout, Elt12);
						cout << endl;

						cout << "Elt23=" << endl;
						A->Group_element->print_quick(
								cout, Elt23);
						cout << endl;

						cout << "Elt12_3=" << endl;
						A->Group_element->print_quick(
								cout, Elt12_3);
						cout << endl;

						cout << "Elt1_23=" << endl;
						A->Group_element->print_quick(
								cout, Elt1_23);
						cout << endl;

						cout << "i=" << i << " j=" << j << " k=" << k << " error, not associative" << endl;

						exit(1);
					}
				}

			}
		}


	}

	FREE_int(Elt1);
	FREE_int(Elt2);
	FREE_int(Elt3);
	FREE_int(Elt12);
	FREE_int(Elt12_3);
	FREE_int(Elt23);
	FREE_int(Elt1_23);




	if (f_v) {
		cout << "any_group::test_associative_law done" << endl;
	}
}

void any_group::test_inverse(
		int nb_tests,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "any_group::test_inverse" << endl;
	}





	int *Elt1, *Elt2, *Elt3;

	Elt1 = NEW_int(A->elt_size_in_int);
	Elt2 = NEW_int(A->elt_size_in_int);
	Elt3 = NEW_int(A->elt_size_in_int);

	groups::sims *H;

	if (Subgroup_sims == NULL) {
		cout << "any_group::test_inverse Subgroup_sims == NULL" << endl;
		exit(1);
	}


	H = Subgroup_sims;

	if (f_v) {
		cout << "any_group::test_inverse "
				"group order H = " << H->group_order_lint() << endl;
	}




	{
		int i; //, j, k;
		int ret;



		for (i = 0; i < nb_tests; i++) {


			H->random_element(
					Elt1, 0 /* verbose_level */);



			A->Group_element->element_invert(
					Elt1, Elt2, 0);


			A->Group_element->element_mult(
					Elt1, Elt2, Elt3, 0);



			ret = A->Group_element->identity_test_using_images(
					Elt3, verbose_level);

			if (ret == false) {
				cout << "error, the inverse is wrong" << endl;

				cout << "Elt1=" << endl;
				A->Group_element->print_quick(
						cout, Elt1);
				cout << endl;

				cout << "Elt2=" << endl;
				A->Group_element->print_quick(
						cout, Elt2);
				cout << endl;

				cout << "Elt3=" << endl;
				A->Group_element->print_quick(
						cout, Elt3);
				cout << endl;


				cout << "i=" << i << " error, the inverse is wrong" << endl;

				exit(1);
			}
		}


	}

	FREE_int(Elt1);
	FREE_int(Elt2);
	FREE_int(Elt3);




	if (f_v) {
		cout << "any_group::test_inverse done" << endl;
	}
}





}}}

