/*
 * translation_plane_activity_description.cpp
 *
 *  Created on: Sep 16, 2022
 *      Author: betten
 */




#include "../../orbiter_user_interface.h"

using namespace std;


namespace orbiter {
namespace layer6_user_interface {
namespace activities_layer5 {



translation_plane_activity_description::translation_plane_activity_description()
{
	Record_birth();
	f_export_incma = false;

	f_p_rank = false;
	p_rank_p = 0;

	f_report = false;
}

translation_plane_activity_description::~translation_plane_activity_description()
{
	Record_death();
}

int translation_plane_activity_description::read_arguments(
		int argc, std::string *argv,
	int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i;
	miscellaneous::data_structures::string_tools ST;

	if (f_v) {
		cout << "translation_plane_activity_description::read_arguments" << endl;
	}
	for (i = 0; i < argc; i++) {

		if (ST.stringcmp(argv[i], "-export_incma") == 0) {
			f_export_incma = true;
			if (f_v) {
				cout << "-export_incma " << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-p_rank") == 0) {
			f_p_rank = true;
			p_rank_p = ST.strtoi(argv[++i]);
			if (f_v) {
				cout << "-p_rank " << p_rank_p << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-report") == 0) {
			f_report = true;
			if (f_v) {
				cout << "-report " << endl;
			}
		}
		else if (ST.stringcmp(argv[i], "-end") == 0) {
			cout << "-end" << endl;
			break;
		}
		else {
			cout << "translation_plane_activity_description::read_arguments "
					"unrecognized option " << argv[i] << endl;
			exit(1);
		}
	} // next i
	if (f_v) {
		cout << "translation_plane_activity_description::read_arguments done" << endl;
	}
	return i + 1;
}

void translation_plane_activity_description::print()
{
	if (f_export_incma) {
		cout << "-export_incma " << endl;
	}
	if (f_p_rank) {
		cout << "-p_rank " << p_rank_p << endl;
	}
	if (f_report) {
		cout << "-report " << endl;
	}
}


}}}




