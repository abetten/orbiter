/*
 * classification_of_cubic_surfaces_with_double_sixes_activity_description.cpp
 *
 *  Created on: Apr 1, 2021
 *      Author: betten
 */




#include "../../orbiter_user_interface.h"

using namespace std;


namespace orbiter {
namespace layer6_user_interface {
namespace activities_layer5 {




classification_of_cubic_surfaces_with_double_sixes_activity_description::classification_of_cubic_surfaces_with_double_sixes_activity_description()
{
	Record_birth();
	f_report = false;
	std::string report_options;
	//report_options = NULL;

	f_stats = false;
	//std::string stats_prefix;

	f_identify_Eckardt = false;

	f_identify_F13 = false;

	f_identify_Bes = false;

	f_identify_general_abcd = false;

	f_isomorphism_testing = false;
	//std::string isomorphism_testing_surface1_label;
	//std::string isomorphism_testing_surface2_label;

	f_recognize = false;
	//std::string recognize_surface_label;

	f_create_source_code = false;

	f_sweep_Cayley = false;

	f_sweep_Sylvester = false;
	//std::string sweep_Sylvester_fname;
	//std::string sweep_Sylvester_col_label;
	//std::string sweep_Sylvester_col_ago_label;
	//std::string sweep_Sylvester_options;

	f_Sylvester_pentahedral_form_after_sweep = false;
	//std::string Sylvester_pentahedral_form_after_sweep_surface_label;
	//std::string Sylvester_pentahedral_form_after_sweep_fname;
	//std::string Sylvester_pentahedral_form_after_sweep_col_label;
	//std::string Sylvester_pentahedral_form_after_sweep_col_ago_label;

}

classification_of_cubic_surfaces_with_double_sixes_activity_description::~classification_of_cubic_surfaces_with_double_sixes_activity_description()
{
	Record_death();
}

int classification_of_cubic_surfaces_with_double_sixes_activity_description::read_arguments(
	int argc, std::string *argv,
	int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i;
	miscellaneous::data_structures::string_tools ST;

	if (f_v) {
		cout << "classification_of_cubic_surfaces_with_double_sixes_activity_description::read_arguments" << endl;
	}
	for (i = 0; i < argc; i++) {

		cout << "classification_of_cubic_surfaces_with_double_sixes_activity_description::read_arguments, "
				"next argument is " << argv[i] << endl;

		if (ST.stringcmp(argv[i], "-report") == 0) {
			f_report = true;
			report_options.assign(argv[++i]);
			if (f_v) {
				cout << "-report " << report_options << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-stats") == 0) {
			f_stats = true;
			stats_prefix.assign(argv[++i]);
			if (f_v) {
				cout << "-stats " << stats_prefix << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-identify_Eckardt") == 0) {
			f_identify_Eckardt = true;
			if (f_v) {
				cout << "-identify_Eckardt " << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-identify_F13") == 0) {
			f_identify_F13 = true;
			if (f_v) {
				cout << "-identify_F13 " << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-identify_Bes") == 0) {
			f_identify_Bes = true;
			if (f_v) {
				cout << "-identify_Bes " << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-identify_general_abcd") == 0) {
			f_identify_general_abcd = true;
			if (f_v) {
				cout << "-identify_general_abcd " << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-isomorphism_testing") == 0) {
			f_isomorphism_testing = true;
			isomorphism_testing_surface1_label.assign(argv[++i]);
			isomorphism_testing_surface2_label.assign(argv[++i]);
			if (f_v) {
				cout << "-isomorphism_testing "
						<< isomorphism_testing_surface1_label << " "
						<< isomorphism_testing_surface2_label << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-recognize") == 0) {
			f_recognize = true;
			recognize_surface_label.assign(argv[++i]);
			if (f_v) {
				cout << "-recognize "
						<< recognize_surface_label << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-create_source_code") == 0) {
			f_create_source_code = true;
			if (f_v) {
				cout << "-create_source_code " << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-sweep_Cayley") == 0) {
			f_sweep_Cayley = true;
			if (f_v) {
				cout << "-sweep_Cayley " << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-sweep_Sylvester") == 0) {
			f_sweep_Sylvester = true;
			sweep_Sylvester_fname.assign(argv[++i]);
			sweep_Sylvester_col_label.assign(argv[++i]);
			sweep_Sylvester_col_ago_label.assign(argv[++i]);
			sweep_Sylvester_options.assign(argv[++i]);
			if (f_v) {
				cout << "-sweep_Sylvester " << sweep_Sylvester_fname
						<< " " << sweep_Sylvester_col_label
						<< " " << sweep_Sylvester_col_ago_label
						<< " " << sweep_Sylvester_options << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-Sylvester_pentahedral_form_after_sweep") == 0) {
			f_Sylvester_pentahedral_form_after_sweep = true;
			Sylvester_pentahedral_form_after_sweep_surface_label.assign(argv[++i]);
			Sylvester_pentahedral_form_after_sweep_fname.assign(argv[++i]);
			Sylvester_pentahedral_form_after_sweep_col_label.assign(argv[++i]);
			Sylvester_pentahedral_form_after_sweep_col_ago_label.assign(argv[++i]);
			if (f_v) {
				cout << "-Sylvester_pentahedral_form_after_sweep "
						<< Sylvester_pentahedral_form_after_sweep_surface_label
						<< " " << Sylvester_pentahedral_form_after_sweep_fname
						<< " " << Sylvester_pentahedral_form_after_sweep_col_label
						<< " " << Sylvester_pentahedral_form_after_sweep_col_ago_label
						<< endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-end") == 0) {
			if (f_v) {
				cout << "classification_of_cubic_surfaces_with_double_sixes_activity_description::read_arguments -end" << endl;
			}
			break;
		}

		else {
			cout << "classification_of_cubic_surfaces_with_double_sixes_activity_description::read_arguments "
					"unrecognized option " << argv[i] << endl;
			exit(1);
		}
		if (f_v) {
			cout << "classification_of_cubic_surfaces_with_double_sixes_activity_description::read_arguments "
					"looping, i=" << i << endl;
		}
	} // next i
	if (f_v) {
		cout << "classification_of_cubic_surfaces_with_double_sixes_activity_description::read_arguments done" << endl;
	}
	return i + 1;
}

void classification_of_cubic_surfaces_with_double_sixes_activity_description::print()
{
	if (f_report) {
		cout << "-report " << report_options << endl;
	}
	if (f_stats) {
		cout << "-stats " << stats_prefix << endl;
	}
	if (f_identify_Eckardt) {
		cout << "-identify_Eckardt " << endl;
	}
	if (f_identify_F13) {
		cout << "-identify_F13 " << endl;
	}
	if (f_identify_Bes) {
		cout << "-identify_Bes " << endl;
	}
	if (f_identify_general_abcd) {
		cout << "-identify_general_abcd " << endl;
	}
	if (f_isomorphism_testing) {
		cout << "-isomorphism_testing "
				<< isomorphism_testing_surface1_label << " "
				<< isomorphism_testing_surface2_label << endl;
	}
	if (f_recognize) {
		cout << "-recognize "
				<< recognize_surface_label << endl;
	}
	if (f_create_source_code) {
		cout << "-create_source_code " << endl;
	}
	if (f_sweep_Cayley) {
		cout << "-sweep_Cayley " << endl;
	}
	if (f_sweep_Sylvester) {
		cout << "-sweep_Sylvester " << sweep_Sylvester_fname
				<< " " << sweep_Sylvester_col_label
				<< " " << sweep_Sylvester_col_ago_label
				<< " " << sweep_Sylvester_options << endl;
	}
	if (f_Sylvester_pentahedral_form_after_sweep) {
		cout << "-Sylvester_pentahedral_form_after_sweep "
				<< Sylvester_pentahedral_form_after_sweep_surface_label
				<< " " << Sylvester_pentahedral_form_after_sweep_fname
				<< " " << Sylvester_pentahedral_form_after_sweep_col_label
				<< " " << Sylvester_pentahedral_form_after_sweep_col_ago_label
				<< endl;
	}
}




}}}


