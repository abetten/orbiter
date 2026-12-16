/*
 * isomorph_worker.cpp
 *
 *  Created on: Aug 3, 2022
 *      Author: betten
 */




#include "layer1_foundations/foundations.h"
#include "layer2_discreta/discreta.h"
#include "layer3_group_actions/group_actions.h"
#include "classification.h"

using namespace std;

namespace orbiter {
namespace layer4_classification {
namespace isomorph {


isomorph_worker::isomorph_worker()
{
	Record_birth();
	int verbose_level = 1;
	int f_v = (verbose_level >= 1);


	Isomorph_context = NULL;
	Isomorph_global = NULL;
	Iso = NULL;

	nb_rows = -1;
	nb_cols = -1;
	Table = NULL;
	col_label = NULL;

	List_of_cases = NULL;

	f_summary_file_has_changed = false;


	if (f_v) {
		cout << "isomorph_worker::isomorph_worker "
				"before layer2_discreta::discreta_init" << endl;
	}

	layer2_discreta::typed_objects::discreta_init();

	if (f_v) {
		cout << "isomorph_worker::isomorph_worker "
				"after layer2_discreta::discreta_init" << endl;
	}


}

isomorph_worker::~isomorph_worker()
{
	Record_death();
}


void isomorph_worker::init(
		isomorph_context *Isomorph_context,
		int level,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "isomorph_worker::init" << endl;
	}

	isomorph_worker::Isomorph_context = Isomorph_context;

	Isomorph_global = NEW_OBJECT(isomorph_global);

	Iso = NEW_OBJECT(isomorph);

	//int f_use_database_for_starter = true;

	if (f_v) {
		cout << "isomorph_worker::init before Iso->init" << endl;
	}
	Iso->init(
			Isomorph_context,
			//Isomorph_context->Descr->prefix_iso,
			//Isomorph_context->A_base, //A_base,
			//Isomorph_context->A2, // A
			//Isomorph_context->gen,
			//Isomorph_context->target_size, // size,
			level,
			//Isomorph_context->Descr->f_use_database_for_starter,
			//Isomorph_context->Descr->f_implicit_fusion,
			verbose_level);
		// sets size, level and initializes file names




	if (f_v) {
		cout << "isomorph_worker::init after Iso->init" << endl;
	}


	if (f_v) {
		cout << "isomorph_worker::init done" << endl;
	}
}


void isomorph_worker::execute(
		isomorph_context *Isomorph_context,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	miscellaneous::orbiter_kernel_system::file_io Fio;

	if (f_v) {
		cout << "isomorph_worker::execute" << endl;
	}


	//other::orbiter_kernel_system::file_io Fio;


	string fname_summary;

	if (Isomorph_context->Descr->f_summary_file) {
		cout << "isomorph_worker::execute "
				"summary_file " << Isomorph_context->Descr->summary_file_name << endl;


	}
	else {
		cout << "isomorph_worker::execute summary_file please use option -summary_file" << endl;
		exit(1);
	}

	fname_summary = Isomorph_context->Descr->summary_file_name;

	if (f_v) {
		cout << "isomorph_worker::execute "
				"before read_table_of_strings" << endl;
	}

	Fio.Csv_file_support->read_table_of_strings(
			fname_summary, col_label,
			Table, nb_rows, nb_cols,
			verbose_level);

	if (f_v) {
		cout << "isomorph_worker::execute "
				"after read_table_of_strings" << endl;
	}

	int i;
	List_of_cases = NEW_int(nb_rows);
	miscellaneous::data_structures::string_tools String;

	string header;

	header = "Po";

	int col_idx_po;

	if (!String.find_string_in_array(
			col_label, nb_cols,
			header, col_idx_po)) {
		cout << "isomorph_worker::execute "
				"summary_file Cannot find column with label " << header << endl;
		exit(1);
	}


	for (i = 0; i < nb_rows; i++) {
		List_of_cases[i] = std::stoi(Table[i * nb_cols + col_idx_po]);
	}

	if (Isomorph_context->Descr->f_build_db) {

		if (f_v) {
			cout << "isomorph_worker::execute "
					"before build_db" << endl;
		}


		build_db(verbose_level);


		if (f_v) {
			cout << "isomorph_worker::execute "
					"after build_db" << endl;
		}

	}

	else if (Isomorph_context->Descr->f_read_solutions) {


		if (f_v) {
			cout << "isomorph_worker::execute "
					"before read_solutions" << endl;
		}

		read_solutions(verbose_level);

		if (f_v) {
			cout << "isomorph_worker::execute "
					"after read_solutions" << endl;
		}

	}
	else if (Isomorph_context->Descr->f_compute_orbits) {


		if (f_v) {
			cout << "isomorph_worker::execute before "
					"compute_orbits" << endl;
		}

		compute_orbits(verbose_level);


		if (f_v) {
			cout << "isomorph_worker::execute after "
					"isomorph_compute_orbits" << endl;
		}
	}
	else if (Isomorph_context->Descr->f_isomorph_testing) {


		if (f_v) {
			cout << "isomorph_worker::execute "
					"before isomorph_testing" << endl;
		}

		isomorph_testing(verbose_level);

		if (f_v) {
			cout << "isomorph_worker::execute "
					"after isomorph_testing" << endl;
		}
	}
	else if (Isomorph_context->Descr->f_isomorph_report) {


		if (f_v) {
			cout << "isomorph_worker::execute "
					"before isomorph_report" << endl;
		}

		isomorph_report(verbose_level);

		if (f_v) {
			cout << "isomorph_worker::execute "
					"after isomorph_report" << endl;
		}
	}
	else if (Isomorph_context->Descr->f_export_source_code) {


		if (f_v) {
			cout << "isomorph_worker::execute "
					"before export_source_code" << endl;
		}

		export_source_code(verbose_level);

		if (f_v) {
			cout << "isomorph_worker::execute "
					"after export_source_code" << endl;
		}
	}
	else if (Isomorph_context->Descr->f_recognize) {


		if (f_v) {
			cout << "isomorph_worker::execute "
					"before recognize" << endl;
		}

		recognize(Isomorph_context->Descr->recognize_label, verbose_level);

		if (f_v) {
			cout << "isomorph_worker::execute "
					"after recognize" << endl;
		}
	}
	else if (Isomorph_context->Descr->f_classification_graph) {


		if (f_v) {
			cout << "isomorph_worker::execute "
					"before Iso->Folding->write_classification_matrix" << endl;
		}

		Iso->Folding->write_classification_matrix(verbose_level);

		if (f_v) {
			cout << "isomorph_worker::execute "
					"after Iso->Folding->write_classification_matrix" << endl;
		}
	}

	else if (Isomorph_context->Descr->f_delete_graph_files) {

		if (f_v) {
			cout << "isomorph_worker::execute "
					"-delete_graph_files" << endl;
		}

		if (f_v) {
			cout << "isomorph_worker::execute "
					"before delete_graph_files" << endl;
		}

		delete_graph_files(verbose_level);

		if (f_v) {
			cout << "isomorph_worker::execute "
					"after delete_graph_files" << endl;
		}


	}

	else if (Isomorph_context->Descr->f_delete_solution_files) {

		if (f_v) {
			cout << "isomorph_worker::execute "
					"-delete_solution_files" << endl;
		}

		if (f_v) {
			cout << "isomorph_worker::execute "
					"before delete_solution_files" << endl;
		}

		delete_solution_files(verbose_level);

		if (f_v) {
			cout << "isomorph_worker::execute "
					"after delete_solution_files" << endl;
		}

	}


	else if (Isomorph_context->Descr->f_distribute_graph_files) {

		if (f_v) {
			cout << "isomorph_worker::execute "
					"-distribute_graph_files" << endl;
		}

		if (f_v) {
			cout << "isomorph_worker::execute "
					"before distribute_graph_files" << endl;
		}

		distribute_graph_files(
				Isomorph_context->Descr->distribute_graph_files_modulus,
				verbose_level);

		if (f_v) {
			cout << "isomorph_worker::execute "
					"after distribute_graph_files" << endl;
		}

	}


	if (f_summary_file_has_changed) {

		miscellaneous::data_structures::string_tools ST;

		string fname_summary2;

		fname_summary2 = Isomorph_context->Descr->summary_file_name;

		ST.chop_off_extension(fname_summary2);

		fname_summary2 += "_c.csv";

		if (f_v) {
			cout << "isomorph_worker::execute "
					"before write_table_of_strings" << endl;
		}

		Fio.Csv_file_support->write_table_of_strings_with_col_headings(
				fname_summary2,
				nb_rows, nb_cols, Table,
				col_label,
				verbose_level);



		if (f_v) {
			cout << "isomorph_worker::execute "
					"after write_table_of_strings" << endl;
		}


		miscellaneous::orbiter_kernel_system::file_io Fio;

		cout << "isomorph_worker::execute "
				"Written file " << fname_summary2 << " of size "
				<< Fio.file_size(fname_summary2) << endl;


		Isomorph_context->Descr->summary_file_name = fname_summary2;

	}

#if 0
	else if (Isomorph_context->Descr->f_classification_graph) {

		if (f_v) {
			cout << "isomorph_worker::execute before "
					"isomorph_classification_graph" << endl;
		}
		isomorph_classification_graph(A, A2, gen,
			target_size,
			prefix_with_directory, prefix_iso,
			ECA->starter_size,
			verbose_level);
		if (f_v) {
			cout << "isomorph_worker::execute after "
					"isomorph_classification_graph" << endl;
		}
	}
	else if (Isomorph_context->Descr->f_isomorph_report) {

		if (callback_report == NULL) {
			cout << "isomorph_worker::execute "
					"callback_report == NULL" << endl;
			exit(1);
			}
		if (f_v) {
			cout << "isomorph_worker::execute before isomorph_worker" << endl;
		}
		isomorph_worker(A, A2, gen,
			target_size, prefix_with_directory, prefix_iso,
			callback_report, callback_data,
			ECA->starter_size, verbose_level);
		if (f_v) {
			cout << "isomorph_worker::execute after isomorph_worker" << endl;
		}
	}
	else if (Isomorph_context->Descr->f_subset_orbits) {

		isomorph_worker_data WD;

		WD.the_set = NULL;
		WD.set_size = 0;
		WD.callback_data = callback_data;

		if (f_subset_orbits_file) {
			Fio.read_set_from_file(subset_orbits_fname,
					WD.the_set, WD.set_size, verbose_level);
			}
		if (f_v) {
			cout << "isomorph_worker::execute before isomorph_worker" << endl;
		}
		isomorph_worker(A, A2, gen,
			target_size, prefix_with_directory, prefix_iso,
			callback_subset_orbits, &WD,
			ECA->starter_size, verbose_level);
		if (f_v) {
			cout << "isomorph_worker::execute after isomorph_worker" << endl;
		}

		if (WD.the_set) {
			FREE_lint(WD.the_set);
		}
	}
	else if (Isomorph_context->Descr->f_down_orbits) {

		if (f_v) {
			cout << "isomorph_worker::execute before isomorph_compute_down_orbits" << endl;
		}
		isomorph_compute_down_orbits(A, A2, gen,
			target_size,
			prefix_with_directory, prefix_iso,
			callback_data,
			ECA->starter_size, verbose_level);
		if (f_v) {
			cout << "isomorph_worker::execute after isomorph_compute_down_orbits" << endl;
		}
	}
#endif

	if (f_v) {
		cout << "isomorph_worker::execute done" << endl;
	}
}

void isomorph_worker::build_db(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "isomorph_worker::build_db" << endl;
	}
	if (f_v) {
		cout << "isomorph_worker::build_db "
				"before Iso->iso_test_init" << endl;
	}
	Iso->Folding->iso_test_init(verbose_level);
	if (f_v) {
		cout << "isomorph_worker::build_db "
				"after Iso->iso_test_init" << endl;
	}

	int i;

	for (i = 0; i <= Iso->level; i++) {

		if (f_v) {
			cout << "isomorph_worker::build_db "
					"level " << i << " / " << Iso->level << endl;
		}

		if (f_v) {
			cout << "isomorph_worker::build_db "
					"before Iso->Sub->create_level_database" << endl;
		}

		Iso->Sub->create_level_database(
				i, 0 /*verbose_level*/);

		if (f_v) {
			cout << "isomorph_worker::build_db "
					"after Iso->Sub->create_level_database" << endl;
		}
	}
	if (f_v) {
		cout << "isomorph_worker::build_db "
				"after isomorph_build_db" << endl;
	}
	if (f_v) {
		cout << "isomorph_worker::build_db done" << endl;
	}

}

void isomorph_worker::read_solutions(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "isomorph_worker::read_solutions" << endl;
	}

	miscellaneous::data_structures::string_tools String;

	string *fname_array;
	int nb_files;
	//int *List_of_cases;
	int i;


	nb_files = nb_rows;

	string header;

	header = "GraphFile";

	int col_idx;

	if (!String.find_string_in_array(
			col_label, nb_cols,
			header, col_idx)) {
		cout << "isomorph_worker::read_solutions "
				"Cannot find column with label " << header << endl;
		exit(1);
	}


	fname_array = new string[nb_rows];

	for (i = 0; i < nb_files; i++) {

		string fname;
		string fname_sol;

		fname = Table[i * nb_cols + col_idx];
		fname_sol = fname;

		String.chop_off_extension(fname_sol);
		fname_sol += "_sol.csv";

		fname_array[i] = fname_sol;

	}

#if 0
	if (Isomorph_context->Descr->f_list_of_cases) {

		if (f_v) {
			cout << "isomorph_worker::read_solutions list_of_cases_fname "
					<< Isomorph_context->Descr->list_of_cases_fname << endl;
		}

		string fname;
		int m, n;
		int i, a;
		other::orbiter_kernel_system::file_io Fio;


		if (f_v) {
			cout << "isomorph_worker::read_solutions "
					"before Fio.Csv_file_support->int_matrix_read_csv" << endl;
		}
		Fio.Csv_file_support->int_matrix_read_csv(
				Isomorph_context->Descr->list_of_cases_fname,
				List_of_cases,
				m, n, verbose_level);
		if (f_v) {
			cout << "isomorph_worker::read_solutions "
					"after Fio.Csv_file_support->int_matrix_read_csv" << endl;
		}

		nb_files = m;
		fname_array = new string[nb_files];

		if (f_v) {
			cout << "isomorph_worker::read_solutions "
					"nb_files = " << nb_files << endl;
		}

		for (i = 0; i < nb_files; i++) {

			a = List_of_cases[i];
			fname = Isomorph_context->Descr->solution_prefix + Isomorph_context->Descr->base_fname
					+ "_" + std::to_string(Iso->level) + "_" + std::to_string(a) + "_sol.csv";

			fname_array[i] = fname;

		}


	}
	else {


		string fname;
		fname = Isomorph_context->Descr->solution_prefix + Isomorph_context->Descr->base_fname
				+ "_" + std::to_string(Iso->level) + "_sol.csv";


		int i;


		nb_files = Iso->Sub->gen->get_Poo()->nb_orbits_at_level(
				Iso->level); // Iso->nb_starter;
		fname_array = new string[nb_files];
		List_of_cases = NEW_int(nb_files);

		for (i = 0; i < nb_files; i++) {

			List_of_cases[i] = i;

			fname = Isomorph_context->Descr->solution_prefix + Isomorph_context->Descr->base_fname
					+ "_" + std::to_string(i) + "_sol.csv";

			fname_array[i] = fname;

		}

	}
#endif


	if (f_v) {
		int i;
		cout << "isomorph_worker::read_solutions list of cases, file names:" << endl;
		for (i = 0; i < nb_files; i++) {
			cout << i << " : " << fname_array[i] << endl;
		}
		cout << "nb_files = " << nb_files << endl;
	}

	if (f_v) {
		cout << "isomorph_worker::read_solutions "
				"before isomorph_read_solution_files" << endl;
	}

#if 0
	if (f_v) {
		cout << "isomorph_global::read_solutions "
				"before Iso.read_data_files_for_starter" << endl;
	}
	Iso->Sub->read_data_files_for_starter(
			Iso->level,
			Iso->Isomorph_context->Descr->prefix_classify,
			verbose_level);

#endif

	int f_get_statistics = false;
	int f_has_final_test_function = false;
	int *Nb_sol_per_file;

	if (f_v) {
		cout << "isomorph_global::read_solutions "
				"before Iso->Lifting->count_solutions_in_list_of_files" << endl;
	}
	Iso->Lifting->count_solutions_in_list_of_files(
			nb_files, fname_array,
			Isomorph_context->Descr->solution_col_label,
			List_of_cases, Nb_sol_per_file,
			f_get_statistics,
			f_has_final_test_function,
			NULL /* final_test_function */, NULL /* final_test_data */,
			verbose_level);
			//
			// now we know Iso->N, the number of solutions
			// from the clique finder

	if (f_v) {
		cout << "isomorph_global::read_solutions "
				"after Iso->Lifting->count_solutions_in_list_of_files " << endl;
	}
	if (f_v) {
		cout << "isomorph_global::read_solutions "
				"Iso->Lifting->N = " << Iso->Lifting->N << endl;
	}
	//registry_dump_sorted_by_size();

	if (f_v) {
		cout << "isomorph_global::read_solutions "
				"before Iso->Lifting->read_solutions_from_clique_finder" << endl;
	}

	Iso->Lifting->read_solutions_from_clique_finder(
			nb_files, fname_array,
			Isomorph_context->Descr->solution_col_label,
			List_of_cases, Nb_sol_per_file,
			verbose_level);

	if (f_v) {
		cout << "isomorph_global::read_solutions "
				"after Iso->read_solutions_from_clique_finder" << endl;
	}

	if (f_v) {
		cout << "isomorph_global::read_solutions "
				"Iso->Lifting->N = " << Iso->Lifting->N << endl;
	}

	delete [] fname_array;


	if (f_v) {
		cout << "isomorph_worker::read_solutions done" << endl;
	}
}


void isomorph_worker::compute_orbits(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "isomorph_worker::compute_orbits" << endl;
	}

	if (f_v) {
		cout << "isomorph_worker::compute_orbits "
				"before Iso->Lifting->init_solution" << endl;
	}
	Iso->Lifting->init_solution(verbose_level);
	if (f_v) {
		cout << "isomorph_worker::compute_orbits "
				"after Iso->Lifting->init_solution" << endl;
	}

	if (f_v) {
		cout << "isomorph_worker::compute_orbits "
				"before Iso->Lifting->orbits_of_stabilizer" << endl;
	}
	Iso->Lifting->orbits_of_stabilizer(verbose_level);
	if (f_v) {
		cout << "isomorph_worker::compute_orbits "
				"after Iso->Lifting->orbits_of_stabilizer" << endl;
	}

	if (f_v) {
		cout << "isomorph_worker::compute_orbits "
				"before Iso->Lifting->write_orbit_data" << endl;
	}
	Iso->Lifting->write_orbit_data(verbose_level);
	if (f_v) {
		cout << "isomorph_worker::compute_orbits "
				"after Iso->Lifting->write_orbit_data" << endl;
	}


	if (f_v) {
		cout << "isomorph_worker::compute_orbits done" << endl;
	}

}


void isomorph_worker::isomorph_testing(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "isomorph_worker::isomorph_testing" << endl;
	}


	if (f_v) {
		cout << "isomorph_worker::isomorph_testing "
				"before Iso->Lifting->init_solution" << endl;
	}
	Iso->Lifting->init_solution(verbose_level - 1);
	if (f_v) {
		cout << "isomorph_worker::isomorph_testing "
				"after Iso->Lifting->init_solution" << endl;
	}

	if (f_v) {
		cout << "isomorph_worker::isomorph_testing "
				"before Iso->Lifting->load_table_of_solutions" << endl;
	}
	Iso->Lifting->load_table_of_solutions(verbose_level - 1);
	if (f_v) {
		cout << "isomorph_worker::isomorph_testing "
				"after Iso->Lifting->load_table_of_solutions" << endl;
	}

	if (f_v) {
		cout << "isomorph_worker::isomorph_testing "
				"before Iso->Lifting->read_orbit_data" << endl;
	}
	Iso->Lifting->read_orbit_data(verbose_level - 1);
	if (f_v) {
		cout << "isomorph_worker::isomorph_testing "
				"after Iso->Lifting->read_orbit_data" << endl;
	}

	Iso->Sub->depth_completed = Iso->level /*- 2*/;

	if (f_v) {
		cout << "isomorph_worker::isomorph_testing "
				"before Iso->gen->recreate_schreier_vectors_up_to_level" << endl;
	}
	Iso->Sub->gen->get_Poo()->recreate_schreier_vectors_up_to_level(Iso->level - 1,
			verbose_level - 1);
	if (f_v) {
		cout << "isomorph_worker::isomorph_testing "
				"after Iso->gen->recreate_schreier_vectors_up_to_level" << endl;
	}

	int i;

	if (f_v) {
		for (i = 0; i <= Iso->level + 1; i++) {
			cout << "gen->first_node_at_level[" << i << "]="
					<< Iso->Sub->gen->first_node_at_level(i) << endl;
		}
		//cout << "Iso.depth_completed=" << Iso.depth_completed << endl;
	}

#if 0
	cout << "Node 28:" << endl;
	Iso.gen->root[28].print_node(Iso.gen);
#endif

	// allocate Reps:

	if (f_v) {
		cout << "isomorph_worker::isomorph_testing "
				"before Iso->Folding->iso_test_init" << endl;
	}
	Iso->Folding->iso_test_init(verbose_level - 1);
	if (f_v) {
		cout << "isomorph_worker::isomorph_testing "
				"after Iso->Folding->iso_test_init" << endl;
	}

	int f_implicit_fusion = false;

	//Iso.gen->f_allowed_to_show_group_elements = false;

	if (f_v) {
		cout << "isomorph_worker::isomorph_testing "
				"before Iso->Lifting->read_starter_nb_orbits" << endl;
	}
	Iso->Lifting->read_starter_nb_orbits(verbose_level); // added Oct 30, 2014
	if (f_v) {
		cout << "isomorph_worker::isomorph_testing "
				"after Iso->Lifting->read_starter_nb_orbits" << endl;
	}


	if (f_v) {
		cout << "isomorph_worker::isomorph_testing "
				"before Iso->Folding->isomorph_testing" << endl;
	}

	std::string play_back_file_name;

	Iso->Folding->isomorph_testing(
			0 /*t0*/,
			false /*f_play_back*/, play_back_file_name,
			f_implicit_fusion, 1 /* print_mod*/,
			verbose_level);
	if (f_v) {
		cout << "isomorph_worker::isomorph_testing "
				"after Iso->Folding->isomorph_testing" << endl;
	}

	if (f_v) {
		cout << "isomorph_worker::isomorph_testing "
				"before Iso->Folding->Reps->save" << endl;
	}
	Iso->Folding->Reps->save(verbose_level - 1);
	if (f_v) {
		cout << "isomorph_worker::isomorph_testing "
				"after Iso->Folding->Reps->save" << endl;
	}


	miscellaneous::orbiter_kernel_system::file_io Fio;

	long int data1[1000];
	int id, orbit;

	Iso->Lifting->setup_and_open_solution_database(verbose_level - 1);

	string fname;

	fname = Isomorph_context->Descr->prefix_iso + "orbits.txt";

	{
		ofstream fp(fname);
		fp << "# " << Iso->size << endl;
		for (orbit = 0; orbit < Iso->Folding->Reps->count; orbit++) {


			id = Iso->Lifting->orbit_perm[
					Iso->Lifting->flag_orbit_solution_first[
						Iso->Folding->Reps->rep[orbit]]];

			Iso->Lifting->load_solution(
					id, data1, verbose_level - 1);
			if (false) {
				cout << "read representative of orbit " << orbit
						<< " (id=" << id << ")" << endl;
				Lint_vec_print(cout, data1, Iso->size);
				cout << endl;
			}

	#if 0
			for (i = 0; i < Iso.size; i++) {
				cout << setw(8) << data1[i] << ", ";
				}
			cout << endl;
	#endif
			fp << Iso->size;
			for (i = 0; i < Iso->size; i++) {
				fp << " " << data1[i];
			}
			algebra::ring_theory::longinteger_object go;

			Iso->Folding->Reps->stab[orbit]->group_order(go);
			fp << " ";
			go.print_not_scientific(fp);
			fp << endl;

			//write_set_to_file(fname, data1, Iso.size, verbose_level - 1);
		}
		fp << "-1 " << Iso->Folding->Reps->count << endl;

	}

	if (f_v) {
		cout << "isomorph_worker::isomorph_testing "
				<< "Written file " << fname << " of size "
				<< Fio.file_size(fname) << endl;
	}

	Iso->Lifting->close_solution_database(verbose_level - 1);

#if 0
	Iso.print_set_function = callback_print_isomorphism_type_extend_regulus;
	Iso.print_set_data = this;
	Iso.print_isomorphism_types(verbose_level);
#endif

#if 0
	isomorph_testing(A, A2, gen,
		target_size, prefix_with_directory, prefix_iso,
		ECA->starter_size,
		f_event_file, event_file_name, print_mod,
		verbose_level);
#endif


#if 0

	if (f_v) {
		cout << "isomorph_worker::isomorph_testing "
				<< "before isomorph_report" << endl;
	}

	isomorph_report(
			verbose_level);

	if (f_v) {
		cout << "isomorph_worker::isomorph_testing "
				<< "after isomorph_report" << endl;
	}

#endif

	if (f_v) {
		cout << "isomorph_worker::isomorph_testing done" << endl;
	}
}

void isomorph_worker::isomorph_report(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "isomorph_worker::isomorph_report" << endl;
	}


	{

		string fname;
		string author;
		string title;
		string extra_praeamble;


		fname = Iso->prefix + "_isomorphism_types.tex";
		title = "Isomorphism Types";

		if (f_v) {
			cout << "isomorph_worker::isomorph_report fname=" << fname << endl;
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
				cout << "isomorph_worker::create_latex_report "
						"before report" << endl;
			}
			report(ost, verbose_level);
			if (f_v) {
				cout << "isomorph_worker::create_latex_report "
						"after report" << endl;
			}


			L.foot(ost);

		}
		miscellaneous::orbiter_kernel_system::file_io Fio;

		cout << "written file " << fname << " of size "
				<< Fio.file_size(fname) << endl;
	}




	if (f_v) {
		cout << "isomorph_worker::isomorph_report done" << endl;
	}
}

void isomorph_worker::export_source_code(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "isomorph_worker::export_source_code" << endl;
	}


	{

		string fname;


		fname = Iso->prefix + "_classification.cpp";



		{
			ofstream ost(fname);


			if (f_v) {
				cout << "isomorph_worker::export_source_code "
						"before report" << endl;
			}

			int *selection;
			int selection_size;
			int i;

			if (f_v) {
				cout << "isomorph_worker::export_source_code" << endl;
			}
			selection_size = Iso->Folding->Reps->count;
			selection = NEW_int(selection_size);
			for (i = 0; i < selection_size; i++) {
				selection[i] = i;
			}

			miscellaneous::orbiter_kernel_system::os_interface Os;
			string str;

			Os.get_date(str);


			ost << "// file " << fname << endl;
			ost << "// created by Orbiter" << endl;
			ost << "// date " << str << endl;
			ost << "// " << endl;

			Isomorph_global->export_source_code_with_selection(
					*Iso, Iso->prefix,
					ost,
					selection_size, selection,
					verbose_level);

			FREE_int(selection);


			if (f_v) {
				cout << "isomorph_worker::export_source_code "
						"after report" << endl;
			}


		}
		miscellaneous::orbiter_kernel_system::file_io Fio;

		cout << "written file " << fname << " of size "
				<< Fio.file_size(fname) << endl;
	}




	if (f_v) {
		cout << "isomorph_worker::export_source_code done" << endl;
	}
}

void isomorph_worker::report(
		std::ostream &ost, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int f_vv = false; //(verbose_level >= 1);

	if (f_v) {
		cout << "isomorph_worker::report" << endl;
	}

	ost << "\\section{The Objects in Numeric Form}" << endl << endl;



	long int data[1000];

	representatives *Reps;
	int rep;
	int first;
	int id;
	algebra::ring_theory::longinteger_object go;

	if (Iso->Folding->Reps == NULL) {
		cout << "isomorph_worker::report "
				"Iso->Folding->Reps == NULL" << endl;
		exit(1);
	}
	Reps = Iso->Folding->Reps;

	int h, i;

	if (f_v) {
		cout << "isomorph_worker::report "
				"count = " << Reps->count << endl;
	}

	//ost << "\\clearpage" << endl << endl;

	ost << "Number of isomorphism types: " << Reps->count << "\\\\" << endl;

	for (h = 0; h < Reps->count; h++) {
		rep = Iso->Folding->Reps->rep[h];
		first = Iso->Lifting->flag_orbit_solution_first[rep];
		//c = Iso.starter_number[first];
		id = Iso->Lifting->orbit_perm[first];
		Iso->Lifting->load_solution(id, data, verbose_level - 1);

		ost << "Iso-type " << h << ": ";
		ost << "$\\{$";
		for (i = 0; i < Iso->size; i++) {
			ost << data[i];
			if (i < Iso->size - 1) {
				ost << ", ";
			}
		}
		ost << "$\\}_";
		if (Iso->Folding->Reps->stab[h]) {
			Iso->Folding->Reps->stab[h]->group_order(go);
			ost << "{";
			go.print_not_scientific(ost);
			ost << "}" << endl;
		}
		else {
			ost << 1;
		}
		ost << "$";
		ost << "\\\\" << endl;
	}
	ost << "\\begin{verbatim}" << endl << endl;
	for (h = 0; h < Reps->count; h++) {
		rep = Iso->Folding->Reps->rep[h];
		first = Iso->Lifting->flag_orbit_solution_first[rep];
		//c = Iso.starter_number[first];
		id = Iso->Lifting->orbit_perm[first];
		Iso->Lifting->load_solution(id, data, verbose_level - 1);
		ost << "ISO_" << h << "=\"\\" << endl;
		for (i = 0; i < Iso->size; i++) {
			ost << data[i];
			if (i < Iso->size - 1) {
				ost << ", ";
			}
			if (i && (i % 10) == 0) {
				ost << "\\" << endl;
			}
		}
		ost << "\"";
		ost << endl;
		ost << endl;
	}
	ost << "\\end{verbatim}" << endl << endl;
	ost << endl;
	ost << "\\begin{verbatim}" << endl << endl;
	ost << "int " << Iso->prefix << "_size = " << Iso->size << ";" << endl;
	ost << "int " << Iso->prefix << "_nb_reps = " << Reps->count << ";" << endl;
	ost << "int " << Iso->prefix << "_reps[] = {" << endl;
	for (h = 0; h < Reps->count; h++) {
		rep = Iso->Folding->Reps->rep[h];
		first = Iso->Lifting->flag_orbit_solution_first[rep];
		//c = Iso.starter_number[first];
		id = Iso->Lifting->orbit_perm[first];
		Iso->Lifting->load_solution(id, data, verbose_level - 1);
		ost << "\t";
		for (i = 0; i < Iso->size; i++) {
			ost << data[i];
			ost << ", ";
		}
		ost << endl;
	}
	ost << "};" << endl;
	ost << "const char *" << Iso->prefix << "_stab_order[] = {" << endl;
	for (h = 0; h < Reps->count; h++) {


		rep = Iso->Folding->Reps->rep[h];
		first = Iso->Lifting->flag_orbit_solution_first[rep];
		//c = Iso.starter_number[first];
		id = Iso->Lifting->orbit_perm[first];
		Iso->Lifting->load_solution(id, data, verbose_level - 1);
		if (Iso->Folding->Reps->stab[h]) {
			Iso->Folding->Reps->stab[h]->group_order(go);
			ost << "\"";
			go.print_not_scientific(ost);
			ost << "\"," << endl;
		}
		else {
			ost << "\"";
			ost << "1";
			ost << "\"," << endl;
		}
	}
	ost << "};" << endl;

	{
		int *stab_gens_first;
		int *stab_gens_len;
		int fst;

		stab_gens_first = NEW_int(Reps->count);
		stab_gens_len = NEW_int(Reps->count);
		fst = 0;
		ost << "int " << Iso->prefix << "_stab_gens[] = {" << endl;
		for (h = 0; h < Reps->count; h++) {
			data_structures_groups::vector_ge *gens;
			int *tl;
			int j;

			gens = NEW_OBJECT(data_structures_groups::vector_ge);
			tl = NEW_int(Iso->A_base->base_len());

			if (f_vv) {
				cout << "isomorph_global::report_data_in_source_code_inside_tex_with_selection "
						"before extract_strong_generators_in_order" << endl;
			}
			Iso->Folding->Reps->stab[h]->extract_strong_generators_in_order(
					*gens, tl, 0);

			stab_gens_first[h] = fst;
			stab_gens_len[h] = gens->len;
			fst += gens->len;

			for (j = 0; j < gens->len; j++) {
				if (f_vv) {
					cout << "isomorph_worker::isomorph_report "
							"before extract_strong_generators_in_order "
							"generator " << j
							<< " / " << gens->len << endl;
				}
				ost << "";
				Iso->A_base->Group_element->element_print_for_make_element(
						gens->ith(j), ost);
				ost << endl;
			}

			FREE_int(tl);
			FREE_OBJECT(gens);
		}
		ost << "};" << endl;
		ost << "int " << Iso->prefix << "_stab_gens_fst[] = { ";
		for (h = 0; h < Reps->count; h++) {
			ost << stab_gens_first[h];
			if (h < Reps->count - 1) {
				ost << ", ";
			}
		}
		ost << "};" << endl;
		ost << "int " << Iso->prefix << "_stab_gens_len[] = { ";
		for (h = 0; h < Reps->count; h++) {
			ost << stab_gens_len[h];
			if (h < Reps->count - 1) {
				ost << ", ";
			}
		}
		ost << "};" << endl;
		ost << "int " << Iso->prefix << "_make_element_size = "
				<< Iso->A_base->make_element_size << ";" << endl;
	}
	ost << "\\end{verbatim}" << endl << endl;

	if (f_v) {
		cout << "isomorph_worker::report done" << endl;
	}
}

void isomorph_worker::recognize(
		std::string &label, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "isomorph_worker::recognize" << endl;
	}

	long int *data;
	int sz;
	int idx;

	Get_lint_vector_from_label(label,
			data, sz, 0 /* verbose_level */);

	//Get_vector_or_set(label, data, sz); // layer5 only

	if (f_v) {
		cout << "isomorph_worker::recognize set=";
		Lint_vec_print(cout, data, sz);
		cout << endl;
	}

	if (f_v) {
		cout << "isomorph_worker::recognize "
				"before Iso->Folding->identify" << endl;
	}

	idx = Iso->Folding->identify(
			data,
			Isomorph_context->Descr->f_implicit_fusion,
			verbose_level);

	if (f_v) {
		cout << "isomorph_worker::recognize "
				"after Iso->Folding->identify" << endl;
		cout << "isomorph_worker::recognize "
				"transporter:" << endl;
		Iso->Sub->gen->get_A()->Group_element->element_print(
				Iso->Folding->transporter, cout);
	}

	groups::strong_generators *SG;
	groups::strong_generators *SG_orig;

	if (f_v) {
		cout << "isomorph_worker::recognize "
				"before Iso->Folding->Reps->get_stabilizer" << endl;
	}

	Iso->Folding->Reps->get_stabilizer(Iso, idx,
			SG,
			verbose_level - 1);

	if (f_v) {
		cout << "isomorph_worker::recognize "
				"after Iso->Folding->Reps->get_stabilizer" << endl;
	}

	SG_orig = NEW_OBJECT(groups::strong_generators);

	if (f_v) {
		cout << "isomorph_worker::recognize "
				"before init_generators_for_the_conjugate_group_aGav" << endl;
	}

	SG_orig->init_generators_for_the_conjugate_group_aGav(
			SG, Iso->Folding->transporter, 0 /* verbose_level*/);

	if (f_v) {
		cout << "isomorph_worker::recognize "
				"after init_generators_for_the_conjugate_group_aGav" << endl;
	}


	if (f_v) {
		cout << "isomorph_worker::recognize "
				"before test_if_set_is_invariant_under_given_action" << endl;
	}
	SG_orig->test_if_set_is_invariant_under_given_action(Iso->A,
			data, sz, verbose_level);
	if (f_v) {
		cout << "isomorph_worker::recognize "
				"after test_if_set_is_invariant_under_given_action" << endl;
	}

	{

		string fname;
		string author;
		string title;
		string extra_praeamble;


		fname = Iso->prefix + "_aut_group.tex";
		title = "Automorphism Group";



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
				cout << "isomorph_worker::create_latex_report before report" << endl;
			}

			SG_orig->print_generators_tex(ost);

			//report(ost, verbose_level);
			if (f_v) {
				cout << "isomorph_worker::create_latex_report after report" << endl;
			}


			L.foot(ost);

		}
		miscellaneous::orbiter_kernel_system::file_io Fio;

		cout << "written file " << fname << " of size "
				<< Fio.file_size(fname) << endl;
	}




	if (f_v) {
		cout << "isomorph_worker::recognize done" << endl;
	}
}


void isomorph_worker::delete_graph_files(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "isomorph_worker::delete_graph_files" << endl;
	}

	miscellaneous::data_structures::string_tools String;

	string *fname_array;
	int nb_files;
	//int *List_of_cases;
	int i;


	nb_files = nb_rows;

	string header;

	header = "GraphFile";

	int col_idx;

	if (!String.find_string_in_array(
			col_label, nb_cols,
			header, col_idx)) {
		cout << "isomorph_worker::delete_graph_files "
				"Cannot find column with label " << header << endl;
		exit(1);
	}


	fname_array = new string[nb_rows];

	for (i = 0; i < nb_files; i++) {

		string fname;
		//string fname_sol;

		fname = Table[i * nb_cols + col_idx];

#if 0
		fname_sol = fname;

		String.chop_off_extension(fname_sol);
		fname_sol += "_sol.csv";
#endif

		fname_array[i] = fname;

	}


	if (false) {
		int i;
		cout << "isomorph_worker::delete_graph_files list of cases, file names:" << endl;
		for (i = 0; i < nb_files; i++) {
			cout << i << " : " << fname_array[i] << endl;
		}
		cout << "nb_files = " << nb_files << endl;
	}


	for (i = 0; i < nb_files; i++) {
		string cmd;

		cmd = "rm " + fname_array[i];
		system(cmd.c_str());
	}
	if (f_v) {
		cout << "isomorph_worker::delete_graph_files "
				"Deleted " << nb_files << " files" << endl;
	}

	delete [] fname_array;

	if (f_v) {
		cout << "isomorph_worker::delete_graph_files done" << endl;
	}
}

void isomorph_worker::delete_solution_files(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "isomorph_worker::delete_solution_files" << endl;
	}

	miscellaneous::data_structures::string_tools String;

	string *fname_array;
	int nb_files;
	int i;


	nb_files = nb_rows;

	string header;

	header = "GraphFile";

	int col_idx;

	if (!String.find_string_in_array(
			col_label, nb_cols,
			header, col_idx)) {
		cout << "isomorph_worker::delete_solution_files "
				"Cannot find column with label " << header << endl;
		exit(1);
	}


	fname_array = new string[nb_rows];

	for (i = 0; i < nb_files; i++) {

		string fname;
		string fname_sol;

		fname = Table[i * nb_cols + col_idx];

#if 1
		fname_sol = fname;

		String.chop_off_extension(fname_sol);
		fname_sol += "_sol.csv";
#endif

		fname_array[i] = fname_sol;

	}


	if (false) {
		int i;
		cout << "isomorph_worker::delete_solution_files "
				"list of cases, file names:" << endl;
		for (i = 0; i < nb_files; i++) {
			cout << i << " : " << fname_array[i] << endl;
		}
		cout << "nb_files = " << nb_files << endl;
	}


	for (i = 0; i < nb_files; i++) {
		string cmd;

		cmd = "rm " + fname_array[i];
		system(cmd.c_str());
	}
	if (f_v) {
		cout << "isomorph_worker::delete_solution_files "
				"Deleted " << nb_files << " files" << endl;
	}

	delete [] fname_array;

	if (f_v) {
		cout << "isomorph_worker::delete_solution_files done" << endl;
	}
}


void isomorph_worker::distribute_graph_files(
		int modulus,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "isomorph_worker::distribute_graph_files" << endl;
	}
	if (f_v) {
		cout << "isomorph_worker::distribute_graph_files modulus = " << modulus << endl;
	}

	miscellaneous::data_structures::string_tools String;

	string *fname_array;
	int nb_files;
	//int *List_of_cases;
	int i;


	nb_files = nb_rows;

	string header;

	header = "GraphFile";

	int col_idx;

	if (!String.find_string_in_array(
			col_label, nb_cols,
			header, col_idx)) {
		cout << "isomorph_worker::distribute_graph_files "
				"Cannot find column with label " << header << endl;
		exit(1);
	}


	fname_array = new string[nb_rows];

	for (i = 0; i < nb_files; i++) {

		string fname;

		fname = Table[i * nb_cols + col_idx];

		fname_array[i] = fname;

	}


	if (false) {
		int i;
		cout << "isomorph_worker::distribute_graph_files list of cases, file names:" << endl;
		for (i = 0; i < nb_files; i++) {
			cout << i << " : " << fname_array[i] << endl;
		}
		cout << "nb_files = " << nb_files << endl;
	}


	int j;

	for (j = 0; j < modulus; j++) {

		std::filesystem::path p;

		if (Isomorph_context->Descr->f_solution_prefix) {
			p = Isomorph_context->Descr->solution_prefix +  "/" + std::to_string(j);
		}
		else {
			p = std::to_string(j);

		}
		create_directories( p );


	}


	for (i = 0; i < nb_files; i++) {

		j = i % modulus;

		std::filesystem::path p1;

		std::filesystem::path p2;


		p1 = fname_array[i];




		if (Isomorph_context->Descr->f_solution_prefix) {
			p2 = Isomorph_context->Descr->solution_prefix + "/" + std::to_string(j);
		}
		else {
			p2 = std::to_string(j);

		}
		p2 += "/" + fname_array[i];

		std::filesystem::rename(p1, p2);

		Table[i * nb_cols + col_idx] = p2;

	}

	f_summary_file_has_changed = true;

	if (f_v) {
		cout << "isomorph_worker::distribute_graph_files "
				"renamed " << nb_files << " files" << endl;
	}

	delete [] fname_array;

	if (f_v) {
		cout << "isomorph_worker::distribute_graph_files done" << endl;
	}
}



}}}


