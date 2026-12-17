/*
 * packing_was_fixpoints_activity_description.cpp
 *
 *  Created on: Apr 3, 2021
 *      Author: betten
 */


#include "../../orbiter_user_interface.h"

using namespace std;


namespace orbiter {
namespace layer6_user_interface {
namespace activities_layer5 {





packing_was_fixpoints_activity_description::packing_was_fixpoints_activity_description()
{
	Record_birth();
	f_report = false;

	f_print_packing = false;
	//std::string print_packing_text;

	f_compare_files_of_packings = false;
	//std::string compare_files_of_packings_fname1;
	//std::string compare_files_of_packings_fname2;

}

packing_was_fixpoints_activity_description::~packing_was_fixpoints_activity_description()
{
	Record_death();

}

int packing_was_fixpoints_activity_description::read_arguments(
	int argc, std::string *argv,
	int verbose_level)
{
	int i;
	miscellaneous::data_structures::string_tools ST;

	cout << "packing_was_fixpoints_activity_description::read_arguments" << endl;
	for (i = 0; i < argc; i++) {

		cout << "packing_was_fixpoints_activity_description::read_arguments, next argument is " << argv[i] << endl;


		if (ST.stringcmp(argv[i], "-report") == 0) {
			f_report = true;
			cout << "-report" << endl;
		}
		else if (ST.stringcmp(argv[i], "-print_packing") == 0) {
			f_print_packing = true;
			print_packing_text.assign(argv[++i]);
			cout << "-print_packing" << print_packing_text << endl;
		}
		else if (ST.stringcmp(argv[i], "-compare_files_of_packings") == 0) {
			f_compare_files_of_packings = true;
			compare_files_of_packings_fname1.assign(argv[++i]);
			compare_files_of_packings_fname2.assign(argv[++i]);
			cout << "-compare_files_of_packings" << compare_files_of_packings_fname1 << " " << compare_files_of_packings_fname2 << endl;
		}
		else if (ST.stringcmp(argv[i], "-end") == 0) {
			cout << "-end" << endl;
			break;
		}
		else {
			cout << "packing_was_fixpoints_activity_description::read_arguments "
					"unrecognized option " << argv[i] << endl;
			exit(1);
		}
		cout << "packing_was_fixpoints_activity_description::read_arguments looping, i=" << i << endl;
	} // next i
	cout << "packing_was_fixpoints_activity_description::read_arguments done" << endl;
	return i + 1;
}

void packing_was_fixpoints_activity_description::print()
{
	if (f_report) {
		cout << "-report" << endl;
	}
	if (f_print_packing) {
		cout << "-print_packing " << print_packing_text << endl;
	}
	if (f_compare_files_of_packings) {
		cout << "-compare_files_of_packings" << compare_files_of_packings_fname1 << " " << compare_files_of_packings_fname2 << endl;
	}
}




}}}






