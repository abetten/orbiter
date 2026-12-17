/*
 * poset_classification_activity_description.cpp
 *
 *  Created on: Feb 18, 2023
 *      Author: betten
 */


#include "../../orbiter.h"

using namespace std;

namespace orbiter {
namespace layer5_applications {
namespace orbits {


poset_classification_activity_description::poset_classification_activity_description()
{
	Record_birth();
	f_report = false;
	report_options = NULL;

	f_export_level_to_cpp = false;
	export_level_to_cpp_level = 0;

	f_export_history_to_cpp = false;
	export_history_to_cpp_level = 0;

	f_write_tree = false;
	//std::string write_tree_draw_options;

	f_find_node_by_stabilizer_order = false;
	find_node_by_stabilizer_order = 0;


	f_draw_poset = false;
	//std::string draw_poset_draw_options;

	f_draw_full_poset = false;
	//std::string draw_full_poset_draw_options;

	f_plesken_ring = false;

	f_print_data_structure = false;
	f_list = false;
	f_list_all = false;
	f_table_of_nodes = false;
	f_make_relations_with_flag_orbits = false;

	f_level_summary_csv = false;
	f_orbit_reps_csv = false;

	f_node_label_is_group_order = false;
	f_node_label_is_element = false;

	f_show_orbit_decomposition = false;
	f_show_stab = false;
	f_save_stab = false;
	f_show_whole_orbits = false;

	f_export_schreier_trees = false;
	f_draw_schreier_trees = false;
	//schreier_tree_prefix[0] = 0;


	f_test_multi_edge_in_decomposition_matrix = false;

	//std::vector<std::string> recognize;

	f_pair_relations_within_orbit = false;
	pair_relations_within_orbit_idx = -1;

	f_export_orbits_long = false;


	f_export_single_orbit_long = false;
	export_single_orbit_long_level = -1;
	export_single_orbit_long_index = -1;

}

poset_classification_activity_description::~poset_classification_activity_description()
{
	Record_death();
}

int poset_classification_activity_description::read_arguments(
		int argc, std::string *argv,
	int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i;
	miscellaneous::data_structures::string_tools ST;

	if (f_v) {
		cout << "poset_classification_activity_description::read_arguments" << endl;
	}
	for (i = 0; i < argc; i++) {

		if (ST.stringcmp(argv[i], "-report") == 0) {
			f_report = true;

			report_options = NEW_OBJECT(poset_classification::poset_classification_report_options);
			if (f_v) {
				cout << "-report " << endl;
			}
			i += report_options->read_arguments(argc - (i + 1),
				argv + i + 1, verbose_level);

			if (f_v) {
				cout << "done reading -report " << endl;
				cout << "i = " << i << endl;
				cout << "argc = " << argc << endl;
				if (i < argc) {
					cout << "next argument is " << argv[i] << endl;
				}
			}
			if (f_v) {
				cout << "-report" << endl;
				report_options->print();
			}
		}
		else if (ST.stringcmp(argv[i], "-export_level_to_cpp") == 0) {
			f_export_level_to_cpp = true;
			export_level_to_cpp_level = ST.strtoi(argv[++i]);
			if (f_v) {
				cout << "-export_level_to_cpp " << export_level_to_cpp_level << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-export_history_to_cpp") == 0) {
			f_export_history_to_cpp = true;
			export_history_to_cpp_level = ST.strtoi(argv[++i]);
			if (f_v) {
				cout << "-export_history_to_cpp " << export_history_to_cpp_level << endl;
			}
		}

		else if (ST.stringcmp(argv[i], "-write_tree") == 0) {
			f_write_tree = true;
			write_tree_draw_options.assign(argv[++i]);
			if (f_v) {
				cout << "-write_tree " << write_tree_draw_options << endl;
			}
		}

		else if (ST.stringcmp(argv[i], "-find_node_by_stabilizer_order") == 0) {
			f_find_node_by_stabilizer_order = true;
			find_node_by_stabilizer_order = ST.strtoi(argv[++i]);
			if (f_v) {
				cout << "-find_node_by_stabilizer_order "
						<< find_node_by_stabilizer_order << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-draw_poset") == 0) {
			f_draw_poset = true;
			draw_poset_draw_options.assign(argv[++i]);
			if (f_v) {
				cout << "-draw_poset " << draw_poset_draw_options << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-draw_full_poset") == 0) {
			f_draw_full_poset = true;
			draw_full_poset_draw_options.assign(argv[++i]);
			if (f_v) {
				cout << "-draw_full_poset " << draw_full_poset_draw_options << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-plesken_ring") == 0) {
			f_plesken_ring = true;
			if (f_v) {
				cout << "-plesken_ring " << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-print_data_structure") == 0) {
			f_print_data_structure = true;
			if (f_v) {
				cout << "-print_data_structure " << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-list") == 0) {
			f_list = true;
			if (f_v) {
				cout << "-list" << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-list_all") == 0) {
			f_list_all = true;
			if (f_v) {
				cout << "-list_all" << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-table_of_nodes") == 0) {
			f_table_of_nodes = true;
			if (f_v) {
				cout << "-table_of_nodes" << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-make_relations_with_flag_orbits") == 0) {
			f_make_relations_with_flag_orbits = true;
			if (f_v) {
				cout << "-make_relation_with_flag_orbits" << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-level_summary_csv") == 0) {
			f_level_summary_csv = true;
			if (f_v) {
				cout << "-level_summary_csv" << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-orbit_reps_csv") == 0) {
			f_orbit_reps_csv = true;
			if (f_v) {
				cout << "-orbit_reps_csv" << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-node_label_is_group_order") == 0) {
			f_node_label_is_group_order = true;
			if (f_v) {
				cout << "-node_label_is_group_order" << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-node_label_is_element") == 0) {
			f_node_label_is_element = true;
			if (f_v) {
				cout << "-node_label_is_element" << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-show_orbit_decomposition") == 0) {
			f_show_orbit_decomposition = true;
			if (f_v) {
				cout << "-show_orbit_decomposition" << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-show_stab") == 0) {
			f_show_stab = true;
			if (f_v) {
				cout << "-show_stab" << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-save_stab") == 0) {
			f_save_stab = true;
			if (f_v) {
				cout << "-save_stab" << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-show_whole_orbits") == 0) {
			f_show_whole_orbits = true;
			if (f_v) {
				cout << "-show_whole_orbit" << endl;
			}
		}

		else if (ST.stringcmp(argv[i], "-export_schreier_trees") == 0) {
			f_export_schreier_trees = true;
			if (f_v) {
				cout << "-export_schreier_trees" << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-draw_schreier_trees") == 0) {
			f_draw_schreier_trees = true;
			schreier_tree_prefix.assign(argv[++i]);
			if (f_v) {
				cout << "-draw_schreier_trees " << schreier_tree_prefix << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-test_multi_edge_in_decomposition_matrix") == 0) {
			f_test_multi_edge_in_decomposition_matrix = true;
			if (f_v) {
				cout << "-test_multi_edge_in_decomposition_matrix " << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-recognize") == 0) {
			string s;
			s.assign(argv[++i]);
			recognize.push_back(s);
			if (f_v) {
				cout << "-recognize " << s << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-pair_relations_within_orbit") == 0) {
			f_pair_relations_within_orbit = true;
			pair_relations_within_orbit_idx = ST.strtoi(argv[++i]);
			if (f_v) {
				cout << "-pair_relations_within_orbit "
						<< pair_relations_within_orbit_idx << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-export_orbits_long") == 0) {
			f_export_orbits_long = true;
			if (f_v) {
				cout << "-export_orbits_long " << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-export_single_orbit_long") == 0) {
			f_export_single_orbit_long = true;
			export_single_orbit_long_level = ST.strtoi(argv[++i]);
			export_single_orbit_long_index = ST.strtoi(argv[++i]);
			if (f_v) {
				cout << "-export_single_orbit_long "
						<< " " << export_single_orbit_long_level
						<< " " << export_single_orbit_long_index
						<< endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-end") == 0) {
			cout << "-end" << endl;
			break;
		}
		else {
			cout << "poset_classification_activity_description::read_arguments "
					"unrecognized option " << argv[i] << endl;
			exit(1);
		}
	} // next i
	if (f_v) {
		cout << "poset_classification_activity_description::read_arguments done" << endl;
	}
	return i + 1;
}

void poset_classification_activity_description::print()
{
	if (f_report) {
		cout << "-report ";
		report_options->print();
	}
	if (f_export_level_to_cpp) {
		cout << "-export_level_to_cpp " << export_level_to_cpp_level << endl;
	}
	if (f_export_history_to_cpp) {
		cout << "-export_history_to_cpp " << export_history_to_cpp_level << endl;
	}

	if (f_write_tree) {
		cout << "-write_tree " << write_tree_draw_options << endl;
	}
	if (f_find_node_by_stabilizer_order) {
		cout << "-find_node_by_stabilizer_order "
				<< find_node_by_stabilizer_order << endl;
	}
	if (f_draw_poset) {
		cout << "-draw_poset " << draw_poset_draw_options << endl;
	}
	if (f_draw_full_poset) {
		cout << "-draw_full_poset " << draw_full_poset_draw_options << endl;
	}
	if (f_plesken_ring) {
		cout << "-plesken_ring" << endl;
	}
	if (f_print_data_structure) {
		cout << "-print_data_structure" << endl;
	}
	if (f_list) {
		cout << "-list" << endl;
	}
	if (f_list_all) {
		cout << "-list_all" << endl;
	}
	if (f_table_of_nodes) {
		cout << "-table_of_nodes" << endl;
	}
	if (f_make_relations_with_flag_orbits) {
		cout << "-make_relations_with_flag_orbits" << endl;
	}
	if (f_level_summary_csv) {
		cout << "-level_summary_csv" << endl;
	}
	if (f_orbit_reps_csv) {
		cout << "-orbit_reps_csv" << endl;
	}
	if (f_node_label_is_group_order) {
		cout << "-node_label_is_group_order" << endl;
	}
	if (f_node_label_is_element) {
		cout << "-node_label_is_element" << endl;
	}
	if (f_show_orbit_decomposition) {
		cout << "-show_orbit_decomposition" << endl;
	}
	if (f_show_stab) {
		cout << "-show_stab" << endl;
	}
	if (f_save_stab) {
		cout << "-save_stab" << endl;
	}
	if (f_show_whole_orbits) {
		cout << "-show_whole_orbits" << endl;
	}
	if (f_export_schreier_trees) {
		cout << "-export_schreier_trees" << endl;
	}
	if (f_node_label_is_group_order) {
		cout << "-node_label_is_group_order" << endl;
	}
	if (f_test_multi_edge_in_decomposition_matrix) {
		cout << "-test_multi_edge_in_decomposition_matrix" << endl;
	}
	if (recognize.size()) {
		int i;
		for (i = 0; i < recognize.size(); i++) {
			cout << "-recognize " << recognize[i] << endl;
		}

	}
	if (f_pair_relations_within_orbit) {
		cout << "-pair_relations_within_orbit "
				<< pair_relations_within_orbit_idx << endl;
	}
	if (f_export_orbits_long) {
		cout << "-export_orbits_long " << endl;
	}
	if (f_export_single_orbit_long) {
		cout << "-export_single_orbit_long "
				<< " " << export_single_orbit_long_level
				<< " " << export_single_orbit_long_index
				<< endl;
	}
}


}}}




