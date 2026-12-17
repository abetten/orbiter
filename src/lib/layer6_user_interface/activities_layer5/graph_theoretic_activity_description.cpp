/*
 * graph_theoretic_activity_description.cpp
 *
 *  Created on: Apr 26, 2020
 *      Author: betten
 */





#include "../../orbiter_user_interface.h"

using namespace std;


namespace orbiter {
namespace layer6_user_interface {
namespace activities_layer5 {


graph_theoretic_activity_description::graph_theoretic_activity_description()
{
	Record_birth();

	// TABLES/graph_theoretic_activity.tex

	f_find_cliques = false;
	Clique_finder_control = NULL;

	f_test_SRG_property = false;

	f_test_Neumaier_property = false;
	test_Neumaier_property_clique_size = 0;

	f_find_subgraph = false;
	//std::string find_subgraph_label;

	f_test_automorphism_property_of_group = false;
	//std::string test_automorphism_property_of_group_label;

	f_common_neighbors = false;
	//std::string common_neighbors_set;


	f_export_magma = false;
	f_export_maple = false;
	f_export_csv = false;
	f_export_graphviz = false;

	f_print = false;

	f_sort_by_colors = false;

	f_A_powers = false;
	f_A_powers_max = 0;

	f_distance_from = false;
	distance_from_vertex = -1;

	f_split = false;
	//std::string split_input_fname;
	//std::string split_by_file = NULL;

	f_split_by_starters = false;
	//std::string split_by_starters_fname_reps;
	//std::string split_by_starters_col_label;

	f_combine_by_starters = false;
	//std::string combine_by_starters_fname_reps;
	//std::string combine_by_starters_col_label;
	//std::string combine_by_starters_mask_fname_solutions;


	f_split_by_clique = false;
	//std::string split_by_clique_label;
	//std::string split_by_clique_set;

	f_save = false;

	f_automorphism_group_colored_graph = false;
	f_automorphism_group = false;

	f_canonical_form = false;

	f_classify = false;

	f_properties = false;

	f_girth_assuming_vertex_transitivity = false;

	f_eigenvalues = false;

	f_eigenvalues_report = false;

	f_draw = false;
	//std::string draw_options;

	f_create_distance_poset = false;
	create_distance_poset_vertex = 0;

	f_test_if_distance_regular = false;
	test_if_distance_regular_vertex = 0;

	f_test_if_almost_distance_regular = false;
	test_if_almost_distance_regular_vertex = 0;

	f_equitable_partition = false;
	equitable_partition_vertex = 0;

}

graph_theoretic_activity_description::~graph_theoretic_activity_description()
{
	Record_death();
}

int graph_theoretic_activity_description::read_arguments(
	int argc, std::string *argv,
	int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i;
	miscellaneous::data_structures::string_tools ST;

	if (f_v) {
		cout << "graph_theoretic_activity_description::read_arguments" << endl;
	}
	for (i = 0; i < argc; i++) {
		if (ST.stringcmp(argv[i], "-find_cliques") == 0) {
			f_find_cliques = true;
			Clique_finder_control = NEW_OBJECT(combinatorics::graph_theory::clique_finder_control);
			i += Clique_finder_control->parse_arguments(argc - i - 1, argv + i + 1);
		}
		else if (ST.stringcmp(argv[i], "-test_SRG_property") == 0) {
			f_test_SRG_property = true;
			if (f_v) {
				cout << "-test_SRG_property " << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-test_Neumaier_property") == 0) {
			f_test_Neumaier_property = true;
			test_Neumaier_property_clique_size = ST.strtoi(argv[++i]);
			if (f_v) {
				cout << "-test_Neumaier_property " << test_Neumaier_property_clique_size << endl;
			}
		}

		else if (ST.stringcmp(argv[i], "-find_subgraph") == 0) {
			f_find_subgraph = true;
			find_subgraph_label.assign(argv[++i]);
			if (f_v) {
				cout << "-find_subgraph " << find_subgraph_label << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-test_automorphism_property_of_group") == 0) {
			f_test_automorphism_property_of_group = true;
			test_automorphism_property_of_group_label.assign(argv[++i]);
			if (f_v) {
				cout << "-test_automorphism_property_of_group "
						<< test_automorphism_property_of_group_label << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-common_neighbors") == 0) {
			f_common_neighbors = true;
			common_neighbors_set.assign(argv[++i]);
			if (f_v) {
				cout << "-common_neighbors " << common_neighbors_set << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-export_magma") == 0) {
			f_export_magma = true;
			if (f_v) {
				cout << "-export_magma" << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-export_maple") == 0) {
			f_export_maple = true;
			if (f_v) {
				cout << "-export_maple" << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-export_csv") == 0) {
			f_export_csv = true;
			if (f_v) {
				cout << "-export_csv" << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-export_graphviz") == 0) {
			f_export_graphviz = true;
			if (f_v) {
				cout << "-export_graphviz" << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-print") == 0) {
			f_print = true;
			if (f_v) {
				cout << "-print" << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-sort_by_colors") == 0) {
			f_sort_by_colors = true;
			if (f_v) {
				cout << "-sort_by_colors " << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-A_powers") == 0) {
			f_A_powers = true;
			f_A_powers_max = ST.strtoi(argv[++i]);
			if (f_v) {
				cout << "-A_powers " << f_A_powers_max << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-distance_from") == 0) {
			f_distance_from = true;
			distance_from_vertex = ST.strtoi(argv[++i]);
			if (f_v) {
				cout << "-distance_from " << distance_from_vertex << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-split") == 0) {
			f_split = true;
			split_input_fname.assign(argv[++i]);
			split_by_file.assign(argv[++i]);
			if (f_v) {
				cout << "-split " << split_input_fname << " " << split_by_file << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-split_by_starters") == 0) {
			f_split_by_starters = true;
			split_by_starters_fname_reps.assign(argv[++i]);
			split_by_starters_col_label.assign(argv[++i]);
			if (f_v) {
				cout << "-split_by_starters " << split_by_starters_fname_reps
						<< " " << split_by_starters_col_label << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-combine_by_starters") == 0) {
			f_combine_by_starters = true;
			combine_by_starters_fname_reps.assign(argv[++i]);
			combine_by_starters_col_label.assign(argv[++i]);
			combine_by_starters_mask_fname_solutions.assign(argv[++i]);
			if (f_v) {
				cout << "-combine_by_starters "
						<< combine_by_starters_fname_reps << " "
						<< combine_by_starters_col_label  << " "
						<< combine_by_starters_mask_fname_solutions  << " "
						<< endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-split_by_clique") == 0) {
			f_split_by_clique = true;
			split_by_clique_label.assign(argv[++i]);
			split_by_clique_set.assign(argv[++i]);
			if (f_v) {
				cout << "-split_by_clique " << split_by_clique_label
						<< " " << split_by_clique_set << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-save") == 0) {
			f_save = true;
			if (f_v) {
				cout << "-save " << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-automorphism_group_colored_graph") == 0) {
			f_automorphism_group_colored_graph = true;
			if (f_v) {
				cout << "-automorphism_group_colored_graph " << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-automorphism_group") == 0) {
			f_automorphism_group = true;
			if (f_v) {
				cout << "-automorphism_group " << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-canonical_form") == 0) {
			f_canonical_form = true;
			if (f_v) {
				cout << "-canonical_form " << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-classify") == 0) {
			f_classify = true;
			if (f_v) {
				cout << "-classify " << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-properties") == 0) {
			f_properties = true;
			if (f_v) {
				cout << "-properties " << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-girth_assuming_vertex_transitivity") == 0) {
			f_girth_assuming_vertex_transitivity = true;
			if (f_v) {
				cout << "-girth_assuming_vertex_transitivity " << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-girth_assuming_vertex_transitivity") == 0) {
			f_girth_assuming_vertex_transitivity = true;
			if (f_v) {
				cout << "-girth_assuming_vertex_transitivity " << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-eigenvalues") == 0) {
			f_eigenvalues = true;
			if (f_v) {
				cout << "-eigenvalues " << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-eigenvalues_report") == 0) {
			f_eigenvalues_report = true;
			if (f_v) {
				cout << "-eigenvalues_report " << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-draw") == 0) {
			f_draw = true;
			draw_options.assign(argv[++i]);
			if (f_v) {
				cout << "-draw " << draw_options << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-create_distance_poset") == 0) {
			f_create_distance_poset = true;
			create_distance_poset_vertex = ST.strtoi(argv[++i]);
			if (f_v) {
				cout << "-create_distance_poset "
						<< create_distance_poset_vertex << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-test_if_distance_regular") == 0) {
			f_test_if_distance_regular = true;
			test_if_distance_regular_vertex = ST.strtoi(argv[++i]);
			if (f_v) {
				cout << "-test_if_distance_regular "
						<< test_if_distance_regular_vertex << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-test_if_almost_distance_regular") == 0) {
			f_test_if_almost_distance_regular = true;
			test_if_almost_distance_regular_vertex = ST.strtoi(argv[++i]);
			if (f_v) {
				cout << "-test_if_almost_distance_regular "
						<< test_if_almost_distance_regular_vertex << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-equitable_partition") == 0) {
			f_equitable_partition = true;
			equitable_partition_vertex = ST.strtoi(argv[++i]);
			if (f_v) {
				cout << "-equitable_partition "
						<< equitable_partition_vertex << endl;
			}
		}

		else if (ST.stringcmp(argv[i], "-end") == 0) {
			if (f_v) {
				cout << "-end" << endl;
			}
			break;
		}
		else {
			cout << "graph_theoretic_activity_description::read_arguments "
					"unrecognized option " << argv[i] << endl;
			exit(1);
		}

	} // next i
	if (f_v) {
		cout << "graph_theoretic_activity_description::read_arguments done" << endl;
	}
	return i + 1;
}

void graph_theoretic_activity_description::print()
{
	if (f_find_cliques) {
		cout << "-find_cliques" << endl;
		Clique_finder_control->print();
	}
	if (f_test_SRG_property) {
		cout << "-test_SRG_property " << endl;
	}
	if (f_test_Neumaier_property) {
		cout << "-test_Neumaier_property " << test_Neumaier_property_clique_size << endl;
	}
	if (f_find_subgraph) {
		cout << "-find_subgraph " << find_subgraph_label << endl;
	}
	if (f_test_automorphism_property_of_group) {
		cout << "-test_automorphism_property_of_group "
				<< test_automorphism_property_of_group_label << endl;
	}
	if (f_common_neighbors) {
		cout << "-common_neighbors " << common_neighbors_set << endl;
	}

	if (f_export_magma) {
		cout << "-export_magma" << endl;
	}
	if (f_export_maple) {
		cout << "-export_maple" << endl;
	}
	if (f_export_csv) {
		cout << "-export_csv" << endl;
	}
	if (f_export_graphviz) {
		cout << "-export_graphviz" << endl;
	}
	if (f_print) {
		cout << "-print" << endl;
	}
	if (f_sort_by_colors) {
		cout << "-sort_by_colors " << endl;
	}
	if (f_A_powers) {
		cout << "-A_powers " << f_A_powers_max << endl;
	}
	if (f_distance_from) {
		cout << "-distance_from " << distance_from_vertex << endl;
	}
	if (f_split) {
		cout << "-split " << split_input_fname << " " << split_by_file << endl;
	}
	if (f_split_by_starters) {
		cout << "-split_by_starters " << split_by_starters_fname_reps
				<< " " << split_by_starters_col_label << endl;
	}
	if (f_combine_by_starters) {
		cout << "-combine_by_starters "
				<< combine_by_starters_fname_reps << " "
				<< combine_by_starters_col_label  << " "
				<< combine_by_starters_mask_fname_solutions  << " "
				<< endl;
	}
	if (f_split_by_clique) {
		cout << "-split_by_clique " << split_by_clique_label
				<< " " << split_by_clique_set << endl;
	}
	if (f_save) {
		cout << "-save " << endl;
	}
	if (f_automorphism_group_colored_graph) {
		cout << "-automorphism_group_colored_graph " << endl;
	}
	if (f_automorphism_group) {
		cout << "-automorphism_group " << endl;
	}
	if (f_canonical_form) {
		cout << "-canonical_form " << endl;
	}
	if (f_classify) {
		cout << "-classify " << endl;
	}
	if (f_properties) {
		cout << "-properties " << endl;
	}
	if (f_girth_assuming_vertex_transitivity) {
		cout << "-girth_assuming_vertex_transitivity " << endl;
	}
	if (f_eigenvalues) {
		cout << "-eigenvalues " << endl;
	}
	if (f_eigenvalues_report) {
		cout << "-eigenvalues_report " << endl;
	}
	if (f_draw) {
		cout << "-draw " << draw_options << endl;
	}
	if (f_create_distance_poset) {
		cout << "-create_distance_poset " << create_distance_poset_vertex << endl;
	}
	if (f_test_if_distance_regular) {
		cout << "-test_if_distance_regular "
				<< test_if_distance_regular_vertex << endl;
	}
	if (f_test_if_almost_distance_regular) {
		cout << "-test_if_almost_distance_regular "
				<< test_if_almost_distance_regular_vertex << endl;
	}
	if (f_equitable_partition) {
		cout << "-equitable_partition "
				<< equitable_partition_vertex << endl;
	}
}


}}}


