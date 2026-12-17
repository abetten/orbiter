/*
 * interface_algebra.cpp
 *
 *  Created on: Apr 26, 2020
 *      Author: betten
 */




#include "../../orbiter_user_interface.h"

using namespace std;


namespace orbiter {
namespace layer6_user_interface {
namespace activities {


interface_algebra::interface_algebra()
{
	Record_birth();

	f_primitive_root = false;
	//std::string primitive_root_p;

	f_smallest_primitive_root = false;
	smallest_primitive_root_p = 0;

	f_smallest_primitive_root_interval = false;
	smallest_primitive_root_interval_min = 0;
	smallest_primitive_root_interval_max = 0;

	f_number_of_primitive_roots_interval = false;

	f_inverse_mod = false;
	inverse_mod_a = 0;
	inverse_mod_n = 0;
	//cout << "interface_cryptography::interface_cryptography 00g" << endl;

	f_extended_gcd = false;
	extended_gcd_a = 0;
	extended_gcd_b = 0;

	f_power_mod = false;
	//std::string power_mod_a;
	//std::string power_mod_k;
	//std::string power_mod_n;
	//cout << "interface_cryptography::interface_cryptography 00h" << endl;

	f_discrete_log = false;
	//cout << "interface_cryptography::interface_cryptography 0b" << endl;
	discrete_log_y = 0;
	discrete_log_a = 0;
	discrete_log_m = 0;

	f_square_root = false;
	//square_root_number = NULL;

	f_square_root_mod = false;
	//square_root_mod_a = NULL;
	//square_root_mod_m = NULL;
	//cout << "interface_cryptography::interface_cryptography 1a" << endl;

	f_all_square_roots_mod_n = false;
	//std::string f_all_square_roots_mod_n_a;
	//std::string f_all_square_roots_mod_n_n;



	f_count_subprimitive = false;
	count_subprimitive_Q_max = 0;
	count_subprimitive_H_max = 0;


	f_order_of_q_mod_n = false;
	order_of_q_mod_n_q = 0;
	order_of_q_mod_n_n_min = 0;
	order_of_q_mod_n_n_max = 0;

	f_eulerfunction_interval = false;
	eulerfunction_interval_n_min = 0;
	eulerfunction_interval_n_max = 0;

	f_jacobi = false;
	jacobi_top = 0;
	jacobi_bottom = 0;

	f_Chinese_remainders = false;
	//std::string Chinese_remainders_R;
	//std::string Chinese_remainders_M;

	f_draw_mod_n = false;
	//std::string Draw_mod_n_options;
	Draw_mod_n_description = NULL;




	// Section 10.1
	// TABLES/interface_algebra.csv


	f_power_function_mod_n = false;
	power_function_mod_n_k = 0;
	power_function_mod_n_n = 0;

#if 0
	f_all_rational_normal_forms = false;
	//std::string all_rational_normal_forms_finite_field_label;
	all_rational_normal_forms_d = 0;
#endif

	f_compute_rational_normal_form = false;
	//std::string compute_rational_normal_form_field_label;
	compute_rational_normal_form_d = 0;
	//std::string compute_rational_normal_form_data;

	f_eigenstuff = false;
	//std::string eigenstuff_finite_field_label;
	eigenstuff_n = 0;
	//eigenstuff_coeffs = NULL;
	//eigenstuff_fname = NULL;

	f_smith_normal_form = false;
	//std::string smith_normal_form_matrix

	f_smith_normal_form_from_the_left_only = false;
	//std::string smith_normal_form_from_the_left_only_matrix;


	// representation theory:

	f_character_table_symmetric_group = false;
	character_table_symmetric_group_n = 0;

	f_young_symmetrizer = false;
	young_symmetrizer_n = 0;

	f_young_symmetrizer_sym_4 = false;



	// global group theory:

	f_make_A5_in_PSL_2_q = false;
	make_A5_in_PSL_2_q_q = 0;


	f_order_of_group_Anq = false;
	order_of_group_Anq_n = 0;
	order_of_group_Anq_q = 0;

	f_order_of_group_Bnq = false;
	order_of_group_Bnq_n = 0;
	order_of_group_Bnq_q = 0;

	f_order_of_group_Dnq = false;
	order_of_group_Dnq_n = 0;
	order_of_group_Dnq_q = 0;


	f_boolean_function_as_polynomial = false;
	boolean_function_as_polynomial_nb_variables = 0;
	//std::string boolean_function_as_polynomial_text;

}

interface_algebra::~interface_algebra()
{
	Record_death();
}

void interface_algebra::print_help(
		int argc,
		std::string *argv, int i, int verbose_level)
{
	miscellaneous::data_structures::string_tools ST;

	if (ST.stringcmp(argv[i], "-primitive_root") == 0) {
		cout << "-primitive_root <int : p>" << endl;
	}
	else if (ST.stringcmp(argv[i], "-smallest_primitive_root") == 0) {
		cout << "-smallest_primitive_root <int : p>" << endl;
	}
	else if (ST.stringcmp(argv[i], "-smallest_primitive_root_interval") == 0) {
		cout << "-smallest_primitive_root_interval <int : p_min> <int : p_max>" << endl;
	}
	else if (ST.stringcmp(argv[i], "-number_of_primitive_roots_interval") == 0) {
		cout << "-number_of_primitive_roots_interval <int : p_min> <int : p_max>" << endl;
	}
	else if (ST.stringcmp(argv[i], "-inverse_mod") == 0) {
		cout << "-primitive_root <int : a> <int : n>" << endl;
	}
	else if (ST.stringcmp(argv[i], "-extended_gcd") == 0) {
		cout << "-extended_gcd <int : a> <int : b>" << endl;
	}
	else if (ST.stringcmp(argv[i], "-power_mod") == 0) {
		cout << "-power_mod <int : a> <int : k> <int : n>" << endl;
	}
	else if (ST.stringcmp(argv[i], "-discrete_log") == 0) {
		cout << "-discrete_log <int : y> <int : a> <int : m>" << endl;
	}
	else if (ST.stringcmp(argv[i], "-square_root") == 0) {
		cout << "-square_root <int : number>" << endl;
	}
	else if (ST.stringcmp(argv[i], "-square_root_mod") == 0) {
		cout << "-square_root_mod <int : a> <int : m>" << endl;
	}
	else if (ST.stringcmp(argv[i], "-all_square_roots_mod_n") == 0) {
		cout << "-all_square_roots_mod_n <int : a> <int : n>" << endl;
	}
	else if (ST.stringcmp(argv[i], "-count_subprimitive") == 0) {
		cout << "-count_subprimitive <int : Q_max> <int : H_max>" << endl;
	}
	else if (ST.stringcmp(argv[i], "-order_of_q_mod_n") == 0) {
		cout << "-order_of_q_mod_n <int : q> <int : n_min> <int : n_max>  " << endl;
	}
	else if (ST.stringcmp(argv[i], "-eulerfunction_interval") == 0) {
		cout << "-eulerfunction_interval <int : n_min> <int : n_max>  " << endl;
	}
	else if (ST.stringcmp(argv[i], "-jacobi") == 0) {
		cout << "-jacobi <int : top> <int : bottom>" << endl;
	}
	else if (ST.stringcmp(argv[i], "-Chinese_remainders") == 0) {
		cout << "-Chinese_remainders <string : Remainders> <string : Moduli>" << endl;
	}
	else if (ST.stringcmp(argv[i], "-draw_mod_n") == 0) {
		cout << "-draw_mod_n options descr -end" << endl;
	}

	// Section 10.1
	// TABLES/interface_algebra.csv

	else if (ST.stringcmp(argv[i], "-power_function_mod_n") == 0) {
		cout << "-power_function_mod_n <int : a> <int : n>" << endl;
	}
	else if (ST.stringcmp(argv[i], "-all_rational_normal_forms") == 0) {
		cout << "-all_rational_normal_forms <string : finite_field_label> <int : degree>" << endl;
	}
	else if (ST.stringcmp(argv[i], "-compute_rational_normal_form") == 0) {
		cout << "-compute_rational_normal_form <string : finite_field_label>  <int : d> <string : matrix_entries>" << endl;
	}
	else if (ST.stringcmp(argv[i], "-eigenstuff") == 0) {
		cout << "-eigenstuff <string : finite_field_label> <int : n> <intvec : coeffs>" << endl;
	}
	else if (ST.stringcmp(argv[i], "-smith_normal_form") == 0) {
		cout << "-smith_normal_form <string : matrix_label>" << endl;
	}
	else if (ST.stringcmp(argv[i], "-smith_normal_form_from_the_left_only") == 0) {
		cout << "-smith_normal_form_from_the_left_only <string : matrix_label>" << endl;
	}

	// representation theory:
	else if (ST.stringcmp(argv[i], "-character_table_symmetric_group") == 0) {
		cout << "-character_table_symmetric_group <int : deg> " << endl;
	}
	else if (ST.stringcmp(argv[i], "-young_symmetrizer") == 0) {
		cout << "-young_symmetrizer  " << endl;
	}
	else if (ST.stringcmp(argv[i], "-young_symmetrizer_sym_4") == 0) {
		cout << "-young_symmetrizer_sym_4  " << endl;
	}

	// global group theory:
	else if (ST.stringcmp(argv[i], "-make_A5_in_PSL_2_q") == 0) {
		cout << "-make_A5_in_PSL_2_q <int : q> " << endl;
	}
	else if (ST.stringcmp(argv[i], "-order_of_group_Anq") == 0) {
		cout << "-order_of_group_Anq <int : n> <int : q>" << endl;
	}
	else if (ST.stringcmp(argv[i], "-order_of_group_Bnq") == 0) {
		cout << "-order_of_group_Bnq <int : n> <int : q>" << endl;
	}
	else if (ST.stringcmp(argv[i], "-order_of_group_Dnq") == 0) {
		cout << "-order_of_group_Dnq <int : n> <int : q>" << endl;
	}
	else if (ST.stringcmp(argv[i], "-boolean_function_as_polynomial") == 0) {
		cout << "-boolean_function_as_polynomial <int : nb_var> <string : function>" << endl;
	}
}


int interface_algebra::recognize_keyword(
		int argc,
		std::string *argv, int i, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	miscellaneous::data_structures::string_tools ST;

	if (f_v) {
		cout << "interface_algebra::recognize_keyword" << endl;
	}
	if (i >= argc) {
		return false;
	}
	if (ST.stringcmp(argv[i], "-primitive_root") == 0) {
		return true;
	}
	else if (ST.stringcmp(argv[i], "-smallest_primitive_root") == 0) {
		return true;
	}
	else if (ST.stringcmp(argv[i], "-smallest_primitive_root_interval") == 0) {
		return true;
	}
	else if (ST.stringcmp(argv[i], "-number_of_primitive_roots_interval") == 0) {
		return true;
	}
	else if (ST.stringcmp(argv[i], "-inverse_mod") == 0) {
		return true;
	}
	else if (ST.stringcmp(argv[i], "-extended_gcd") == 0) {
		return true;
	}
	else if (ST.stringcmp(argv[i], "-power_mod") == 0) {
		return true;
	}
	else if (ST.stringcmp(argv[i], "-discrete_log") == 0) {
		return true;
	}
	else if (ST.stringcmp(argv[i], "-square_root") == 0) {
		return true;
	}
	else if (ST.stringcmp(argv[i], "-square_root_mod") == 0) {
		return true;
	}
	else if (ST.stringcmp(argv[i], "-all_square_roots_mod_n") == 0) {
		return true;
	}
	else if (ST.stringcmp(argv[i], "-count_subprimitive") == 0) {
		return true;
	}
	else if (ST.stringcmp(argv[i], "-order_of_q_mod_n") == 0) {
		return true;
	}
	else if (ST.stringcmp(argv[i], "-eulerfunction_interval") == 0) {
		return true;
	}
	else if (ST.stringcmp(argv[i], "-jacobi") == 0) {
		return true;
	}
	else if (ST.stringcmp(argv[i], "-Chinese_remainders") == 0) {
		return true;
	}
	else if (ST.stringcmp(argv[i], "-draw_mod_n") == 0) {
		return true;
	}


	// Section 10.1
	// TABLES/interface_algebra.csv


	else if (ST.stringcmp(argv[i], "-power_function_mod_n") == 0) {
		return true;
	}
	else if (ST.stringcmp(argv[i], "-all_rational_normal_forms") == 0) {
		return true;
	}
	else if (ST.stringcmp(argv[i], "-compute_rational_normal_form") == 0) {
		return true;
	}
	else if (ST.stringcmp(argv[i], "-eigenstuff") == 0) {
		return true;
	}
	else if (ST.stringcmp(argv[i], "-smith_normal_form") == 0) {
		return true;
	}
	else if (ST.stringcmp(argv[i], "-smith_normal_form_from_the_left_only") == 0) {
		return true;
	}

	// representation theory:
	else if (ST.stringcmp(argv[i], "-character_table_symmetric_group") == 0) {
		return true;
	}
	else if (ST.stringcmp(argv[i], "-young_symmetrizer") == 0) {
		return true;
	}
	else if (ST.stringcmp(argv[i], "-young_symmetrizer_sym_4") == 0) {
		return true;
	}

	// global group theory:
	else if (ST.stringcmp(argv[i], "-make_A5_in_PSL_2_q") == 0) {
		return true;
	}
	else if (ST.stringcmp(argv[i], "-order_of_group_Anq") == 0) {
		return true;
	}
	else if (ST.stringcmp(argv[i], "-order_of_group_Bnq") == 0) {
		return true;
	}
	else if (ST.stringcmp(argv[i], "-order_of_group_Dnq") == 0) {
		return true;
	}
	else if (ST.stringcmp(argv[i], "-boolean_function_as_polynomial") == 0) {
		return true;
	}
	if (f_v) {
		cout << "interface_algebra::recognize_keyword not recognizing" << endl;
	}
	return false;
}


void interface_algebra::read_arguments(
		int argc,
		std::string *argv, int &i, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	miscellaneous::data_structures::string_tools ST;

	if (f_v) {
		cout << "interface_algebra::read_arguments" << endl;
	}


	if (f_v) {
		cout << "interface_algebra::read_arguments the next argument is " << argv[i] << endl;
	}

	if (ST.stringcmp(argv[i], "-primitive_root") == 0) {
		f_primitive_root = true;
		primitive_root_p.assign(argv[++i]);
		if (f_v) {
			cout << "-primitive_root " << primitive_root_p << endl;
		}
	}
	else if (ST.stringcmp(argv[i], "-smallest_primitive_root") == 0) {
		f_smallest_primitive_root = true;
		smallest_primitive_root_p = ST.strtoi(argv[++i]);
		if (f_v) {
			cout << "-smallest_primitive_root " << smallest_primitive_root_p << endl;
		}
	}
	else if (ST.stringcmp(argv[i], "-smallest_primitive_root_interval") == 0) {
		f_smallest_primitive_root_interval = true;
		smallest_primitive_root_interval_min = ST.strtoi(argv[++i]);
		smallest_primitive_root_interval_max = ST.strtoi(argv[++i]);
		if (f_v) {
			cout << "-smallest_primitive_root_interval " << smallest_primitive_root_interval_min
					<< " " << smallest_primitive_root_interval_max << endl;
		}
	}
	else if (ST.stringcmp(argv[i], "-number_of_primitive_roots_interval") == 0) {
		f_number_of_primitive_roots_interval = true;
		smallest_primitive_root_interval_min = ST.strtoi(argv[++i]);
		smallest_primitive_root_interval_max = ST.strtoi(argv[++i]);
		if (f_v) {
			cout << "-number_of_primitive_roots_interval " << smallest_primitive_root_interval_min
					<< " " << smallest_primitive_root_interval_max << endl;
		}
	}
	else if (ST.stringcmp(argv[i], "-inverse_mod") == 0) {
		f_inverse_mod = true;
		inverse_mod_a = ST.strtoi(argv[++i]);
		inverse_mod_n = ST.strtoi(argv[++i]);
		if (f_v) {
			cout << "-inverse_mod " << inverse_mod_a << " " << inverse_mod_n << endl;
		}
	}
	else if (ST.stringcmp(argv[i], "-extended_gcd") == 0) {
		f_extended_gcd = true;
		extended_gcd_a = ST.strtoi(argv[++i]);
		extended_gcd_b = ST.strtoi(argv[++i]);
		if (f_v) {
			cout << "-extended_gcd " << extended_gcd_a << " " << extended_gcd_b << endl;
		}
	}
	else if (ST.stringcmp(argv[i], "-power_mod") == 0) {
		f_power_mod = true;
		power_mod_a.assign(argv[++i]);
		power_mod_k.assign(argv[++i]);
		power_mod_n.assign(argv[++i]);
		if (f_v) {
			cout << "-power_mod " << power_mod_a << " " << power_mod_k << " " << power_mod_n << endl;
		}
	}
	else if (ST.stringcmp(argv[i], "-discrete_log") == 0) {
		f_discrete_log = true;
		discrete_log_y = ST.strtoi(argv[++i]);
		discrete_log_a = ST.strtoi(argv[++i]);
		discrete_log_m = ST.strtoi(argv[++i]);
		if (f_v) {
			cout << "-discrete_log " << discrete_log_y << " "
					<< discrete_log_a << " " << discrete_log_m << endl;
		}
	}
	else if (ST.stringcmp(argv[i], "-square_root") == 0) {
		f_square_root = true;
		square_root_number.assign(argv[++i]);
		if (f_v) {
			cout << "-square_root " << square_root_number << endl;
		}
	}
	else if (ST.stringcmp(argv[i], "-square_root_mod") == 0) {
		f_square_root_mod = true;
		square_root_mod_a.assign(argv[++i]);
		square_root_mod_m.assign(argv[++i]);
		if (f_v) {
			cout << "-square_root_mod " << square_root_mod_a << " "
					<< square_root_mod_m << endl;
		}
	}
	else if (ST.stringcmp(argv[i], "-all_square_roots_mod_n") == 0) {
		f_all_square_roots_mod_n = true;
		all_square_roots_mod_n_a.assign(argv[++i]);
		all_square_roots_mod_n_n.assign(argv[++i]);
		if (f_v) {
			cout << "-all_square_roots_mod_n " << all_square_roots_mod_n_a << " "
					<< all_square_roots_mod_n_n << endl;
		}
	}
	else if (ST.stringcmp(argv[i], "-count_subprimitive") == 0) {
		f_count_subprimitive = true;
		count_subprimitive_Q_max = ST.strtoi(argv[++i]);
		count_subprimitive_H_max = ST.strtoi(argv[++i]);
		cout << "-count_subprimitive "
				<< count_subprimitive_Q_max
				<< " " << count_subprimitive_H_max
				<< endl;
	}

	else if (ST.stringcmp(argv[i], "-order_of_q_mod_n") == 0) {
		f_order_of_q_mod_n = true;
		order_of_q_mod_n_q = ST.strtoi(argv[++i]);
		order_of_q_mod_n_n_min = ST.strtoi(argv[++i]);
		order_of_q_mod_n_n_max = ST.strtoi(argv[++i]);
		cout << "-order_of_q_mod_n " << order_of_q_mod_n_q
				<< " " << order_of_q_mod_n_n_min
				<< " " << order_of_q_mod_n_n_max << " " << endl;
	}

	else if (ST.stringcmp(argv[i], "-eulerfunction_interval") == 0) {
		f_eulerfunction_interval = true;
		eulerfunction_interval_n_min = ST.strtoi(argv[++i]);
		eulerfunction_interval_n_max = ST.strtoi(argv[++i]);
		cout << "-eulerfunction_interval "
				<< " " << eulerfunction_interval_n_min
				<< " " << eulerfunction_interval_n_max << " " << endl;
	}
	else if (ST.stringcmp(argv[i], "-jacobi") == 0) {
		f_jacobi = true;
		jacobi_top = ST.strtoi(argv[++i]);
		jacobi_bottom = ST.strtoi(argv[++i]);
		if (f_v) {
			cout << "-jacobi " << jacobi_top << " "
					<< jacobi_bottom << endl;
		}
	}
	else if (ST.stringcmp(argv[i], "-Chinese_remainders") == 0) {
		f_Chinese_remainders = true;
		Chinese_remainders_R.assign(argv[++i]);
		Chinese_remainders_M.assign(argv[++i]);
		if (f_v) {
			cout << "-Chinese_remainders " << Chinese_remainders_R
					<< " " << Chinese_remainders_M << endl;
		}
	}
	else if (ST.stringcmp(argv[i], "-draw_mod_n") == 0) {
		f_draw_mod_n = true;
		cout << "-draw_mod_n " << endl;
		Draw_mod_n_options.assign(argv[++i]);
		Draw_mod_n_description = NEW_OBJECT(miscellaneous::graphics::draw_mod_n_description);
		i += Draw_mod_n_description->read_arguments(argc - (i + 1),
			argv + i + 1, verbose_level);

		cout << "interface_algebra::read_arguments finished "
				"reading -draw_mod_n" << endl;
		cout << "i = " << i << endl;
		cout << "argc = " << argc << endl;
		if (i < argc) {
			cout << "next argument is " << argv[i] << endl;
		}
		cout << "-draw_mod_n " << Draw_mod_n_options << endl;
		Draw_mod_n_description->print();
	}


	// Section 10.1
	// TABLES/interface_algebra.csv


	else if (ST.stringcmp(argv[i], "-power_function_mod_n") == 0) {
		f_power_function_mod_n = true;
		power_function_mod_n_k = ST.strtoi(argv[++i]);
		power_function_mod_n_n = ST.strtoi(argv[++i]);
		cout << "-power_mod_n " << " "
				<< power_function_mod_n_k << " "
				<< power_function_mod_n_n << endl;
	}
#if 0
	else if (ST.stringcmp(argv[i], "-all_rational_normal_forms") == 0) {
		f_all_rational_normal_forms = true;
		all_rational_normal_forms_finite_field_label.assign(argv[++i]);
		all_rational_normal_forms_d = ST.strtoi(argv[++i]);
		if (f_v) {
			cout << "-all_rational_normal_forms "
				<< all_rational_normal_forms_finite_field_label
				<< " " << all_rational_normal_forms_d << endl;
		}
	}
#endif
	else if (ST.stringcmp(argv[i], "-compute_rational_normal_form") == 0) {
		f_compute_rational_normal_form = true;
		compute_rational_normal_form_field_label.assign(argv[++i]);
		compute_rational_normal_form_d = ST.strtoi(argv[++i]);
		compute_rational_normal_form_data.assign(argv[++i]);
		if (f_v) {
			cout << "-compute_rational_normal_form "
				<< compute_rational_normal_form_field_label
				<< " " << compute_rational_normal_form_d
				<< " " << compute_rational_normal_form_data << endl;
		}
	}


	else if (ST.stringcmp(argv[i], "-eigenstuff") == 0) {
		f_eigenstuff = true;
		eigenstuff_finite_field_label.assign(argv[++i]);
		eigenstuff_n = ST.strtoi(argv[++i]);
		eigenstuff_coeffs.assign(argv[++i]);
		if (f_v) {
			cout << "-eigenstuff "
				<< eigenstuff_finite_field_label
				<< " " << eigenstuff_n
				<< " " << eigenstuff_coeffs << endl;
		}
	}
	else if (ST.stringcmp(argv[i], "-smith_normal_form") == 0) {
		f_smith_normal_form = true;
		smith_normal_form_matrix.assign(argv[++i]);
		if (f_v) {
			cout << "-smith_normal_form "
				<< smith_normal_form_matrix << endl;
		}
	}
	else if (ST.stringcmp(argv[i], "-smith_normal_form_from_the_left_only") == 0) {
		f_smith_normal_form_from_the_left_only = true;
		smith_normal_form_from_the_left_only_matrix.assign(argv[++i]);
		if (f_v) {
			cout << "-smith_normal_form_from_the_left_only "
				<< smith_normal_form_from_the_left_only_matrix << endl;
		}
	}


	// representation theory:
	else if (ST.stringcmp(argv[i], "-character_table_symmetric_group") == 0) {
		f_character_table_symmetric_group = true;
		character_table_symmetric_group_n = ST.strtoi(argv[++i]);
		cout << "-character_table_symmetric_group " << character_table_symmetric_group_n << endl;
	}
	else if (ST.stringcmp(argv[i], "-young_symmetrizer") == 0) {
		f_young_symmetrizer = true;
		young_symmetrizer_n = ST.strtoi(argv[++i]);
		cout << "-young_symmetrizer " << " " << young_symmetrizer_n << endl;
	}
	else if (ST.stringcmp(argv[i], "-young_symmetrizer_sym_4") == 0) {
		f_young_symmetrizer_sym_4 = true;
		cout << "-young_symmetrizer_sym_4 " << endl;
	}


	// global group theory:
	else if (ST.stringcmp(argv[i], "-make_A5_in_PSL_2_q") == 0) {
		f_make_A5_in_PSL_2_q = true;
		make_A5_in_PSL_2_q_q = ST.strtoi(argv[++i]);
		cout << "-make_A5_in_PSL_2_q " << make_A5_in_PSL_2_q_q << endl;
	}
	else if (ST.stringcmp(argv[i], "-order_of_group_Anq") == 0) {
		f_order_of_group_Anq = true;
		order_of_group_Anq_n = ST.strtoi(argv[++i]);
		order_of_group_Anq_q = ST.strtoi(argv[++i]);
		if (f_v) {
			cout << "-order_of_group_Anq " << order_of_group_Anq_n << " "
					<< order_of_group_Anq_q << endl;
		}
	}
	else if (ST.stringcmp(argv[i], "-order_of_group_Bnq") == 0) {
		f_order_of_group_Bnq = true;
		order_of_group_Bnq_n = ST.strtoi(argv[++i]);
		order_of_group_Bnq_q = ST.strtoi(argv[++i]);
		if (f_v) {
			cout << "-order_of_group_Bnq " << order_of_group_Bnq_n << " "
					<< order_of_group_Bnq_q << endl;
		}
	}
	else if (ST.stringcmp(argv[i], "-order_of_group_Dnq") == 0) {
		f_order_of_group_Dnq = true;
		order_of_group_Dnq_n = ST.strtoi(argv[++i]);
		order_of_group_Dnq_q = ST.strtoi(argv[++i]);
		if (f_v) {
			cout << "-order_of_group_Dnq " << order_of_group_Dnq_n << " "
					<< order_of_group_Dnq_q << endl;
		}
	}
	else if (ST.stringcmp(argv[i], "-boolean_function_as_polynomial") == 0) {
		f_boolean_function_as_polynomial = true;
		boolean_function_as_polynomial_nb_variables = ST.strtoi(argv[++i]);
		boolean_function_as_polynomial_text.assign(argv[++i]);
		if (f_v) {
			cout << "-boolean_function_as_polynomial " << boolean_function_as_polynomial_nb_variables << " "
					<< boolean_function_as_polynomial_text << endl;
		}
	}


}

void interface_algebra::print()
{
	if (f_primitive_root) {
		cout << "-primitive_root " << primitive_root_p << endl;
	}
	if (f_smallest_primitive_root) {
		cout << "-smallest_primitive_root " << smallest_primitive_root_p << endl;
	}
	if (f_smallest_primitive_root_interval) {
		cout << "-smallest_primitive_root_interval " << smallest_primitive_root_interval_min
				<< " " << smallest_primitive_root_interval_max << endl;
	}
	if (f_number_of_primitive_roots_interval) {
		cout << "-number_of_primitive_roots_interval " << smallest_primitive_root_interval_min
				<< " " << smallest_primitive_root_interval_max << endl;
	}
	if (f_inverse_mod) {
		cout << "-inverse_mod " << inverse_mod_a << " " << inverse_mod_n << endl;
	}
	if (f_extended_gcd) {
		cout << "-extended_gcd " << extended_gcd_a << " " << extended_gcd_b << endl;
	}
	if (f_power_mod) {
		cout << "-power_mod " << power_mod_a << " " << power_mod_k << " " << power_mod_n << endl;
	}
	if (f_discrete_log) {
		cout << "-discrete_log " << discrete_log_y << " "
				<< discrete_log_a << " " << discrete_log_m << endl;
	}
	if (f_square_root) {
		cout << "-square_root " << square_root_number << endl;
	}
	if (f_square_root_mod) {
		cout << "-square_root_mod " << square_root_mod_a << " "
				<< square_root_mod_m << endl;
	}
	if (f_all_square_roots_mod_n) {
		cout << "-all_square_roots_mod_n " << all_square_roots_mod_n_a << " "
				<< all_square_roots_mod_n_n << endl;
	}
	if (f_count_subprimitive) {
		cout << "-count_subprimitive "
				<< count_subprimitive_Q_max
				<< " " << count_subprimitive_H_max
				<< endl;
	}
	if (f_order_of_q_mod_n) {
		cout << "-order_of_q_mod_n " << order_of_q_mod_n_q
				<< " " << order_of_q_mod_n_n_min
				<< " " << order_of_q_mod_n_n_max << " " << endl;
	}
	if (f_eulerfunction_interval) {
		cout << "-eulerfunction_interval "
				<< " " << eulerfunction_interval_n_min
				<< " " << eulerfunction_interval_n_max << " " << endl;
	}
	if (f_jacobi) {
		cout << "-jacobi " << jacobi_top << " "
				<< jacobi_bottom << endl;
	}
	if (f_Chinese_remainders) {
		cout << "-Chinese_remainders " << Chinese_remainders_R
				<< " " << Chinese_remainders_M << endl;
	}
	if (f_draw_mod_n) {
		cout << "-draw_mod_n " << endl;
		Draw_mod_n_description->print();
	}


	// Section 10.1
	// TABLES/interface_algebra.csv


	if (f_power_function_mod_n) {
		cout << "-power_function_mod_n " << " " << power_function_mod_n_k << " " << power_function_mod_n_n << endl;
	}

#if 0
	if (f_all_rational_normal_forms) {
		cout << "-all_rational_normal_forms "
				<< all_rational_normal_forms_finite_field_label
				<< " " << all_rational_normal_forms_d << endl;
	}
#endif

	if (f_compute_rational_normal_form) {
		cout << "-compute_rational_normal_form "
			<< compute_rational_normal_form_field_label
			<< " " << compute_rational_normal_form_d
			<< " " << compute_rational_normal_form_data << endl;
	}
	if (f_eigenstuff) {
		cout << "-eigenstuff "
			<< eigenstuff_finite_field_label << " "
			<< eigenstuff_n << " "
			<< eigenstuff_coeffs << endl;
	}
	if (f_smith_normal_form) {
		cout << "-smith_normal_form "
			<< smith_normal_form_matrix << endl;
	}
	if (f_smith_normal_form_from_the_left_only) {
		cout << "-smith_normal_form_from_the_left_only "
			<< smith_normal_form_from_the_left_only_matrix << endl;
	}


	// representation theory:
	if (f_character_table_symmetric_group) {
		cout << "-character_table_symmetric_group " << character_table_symmetric_group_n << endl;
	}
	if (f_young_symmetrizer) {
		cout << "-young_symmetrizer " << " " << young_symmetrizer_n << endl;
	}
	if (f_young_symmetrizer_sym_4) {
		cout << "-young_symmetrizer_sym_4 " << endl;
	}


	// global group theory:
	if (f_make_A5_in_PSL_2_q) {
		cout << "-make_A5_in_PSL_2_q " << make_A5_in_PSL_2_q_q << endl;
	}
	if (f_order_of_group_Anq) {
		cout << "-order_of_group_Anq " << order_of_group_Anq_n << " "
				<< order_of_group_Anq_q << endl;
	}
	if (f_order_of_group_Bnq) {
		cout << "-order_of_group_Bnq " << order_of_group_Bnq_n << " "
				<< order_of_group_Bnq_q << endl;
	}
	if (f_order_of_group_Dnq) {
		cout << "-order_of_group_Dnq " << order_of_group_Dnq_n << " "
				<< order_of_group_Dnq_q << endl;
	}
	if (f_boolean_function_as_polynomial) {
		cout << "-boolean_function_as_polynomial " << boolean_function_as_polynomial_nb_variables << " "
				<< boolean_function_as_polynomial_text << endl;
	}

}


void interface_algebra::worker(
		int verbose_level)
// called from orbiter_command::execute
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "interface_algebra::worker" << endl;
	}

	if (f_discrete_log) {

		algebra::number_theory::number_theory_domain NT;


		if (f_v) {
			cout << "interface_algebra::worker "
					"before NT.do_discrete_log" << endl;
		}
		NT.do_discrete_log(
				discrete_log_y, discrete_log_a, discrete_log_m,
				verbose_level);
		if (f_v) {
			cout << "interface_algebra::worker "
					"after NT.do_discrete_log" << endl;
		}
	}
	else if (f_primitive_root) {

		algebra::number_theory::number_theory_domain NT;

		//longinteger_domain D;
		algebra::ring_theory::longinteger_object p;

		p.create_from_base_10_string(primitive_root_p);
		if (f_v) {
			cout << "interface_algebra::worker "
					"before NT.do_primitive_root_longinteger" << endl;
		}
		NT.do_primitive_root_longinteger(p, verbose_level);
		if (f_v) {
			cout << "interface_algebra::worker "
					"after NT.do_primitive_root_longinteger" << endl;
		}
	}
	else if (f_smallest_primitive_root) {

		algebra::number_theory::number_theory_domain NT;

		if (f_v) {
			cout << "interface_algebra::worker "
					"before NT.do_smallest_primitive_root" << endl;
		}
		NT.do_smallest_primitive_root(smallest_primitive_root_p, verbose_level);
		if (f_v) {
			cout << "interface_algebra::worker "
					"after NT.do_smallest_primitive_root" << endl;
		}
	}
	else if (f_smallest_primitive_root_interval) {

		algebra::number_theory::number_theory_domain NT;

		if (f_v) {
			cout << "interface_algebra::worker "
					"before NT.do_smallest_primitive_root_interval" << endl;
		}
		NT.do_smallest_primitive_root_interval(
				smallest_primitive_root_interval_min,
				smallest_primitive_root_interval_max, verbose_level);
		if (f_v) {
			cout << "interface_algebra::worker "
					"after NT.do_smallest_primitive_root_interval" << endl;
		}
	}
	else if (f_number_of_primitive_roots_interval) {

		algebra::number_theory::number_theory_domain NT;

		if (f_v) {
			cout << "interface_algebra::worker "
					"before NT.do_number_of_primitive_roots_interval" << endl;
		}
		NT.do_number_of_primitive_roots_interval(
				smallest_primitive_root_interval_min,
				smallest_primitive_root_interval_max, verbose_level);
		if (f_v) {
			cout << "interface_algebra::worker "
					"after NT.do_number_of_primitive_roots_interval" << endl;
		}
	}
	else if (f_inverse_mod) {

		algebra::number_theory::number_theory_domain NT;

		if (f_v) {
			cout << "interface_algebra::worker "
					"before NT.do_inverse_mod" << endl;
		}
		NT.do_inverse_mod(inverse_mod_a, inverse_mod_n, verbose_level);
		if (f_v) {
			cout << "interface_algebra::worker "
					"after NT.do_inverse_mod" << endl;
		}
	}
	else if (f_extended_gcd) {

		algebra::number_theory::number_theory_domain NT;

		if (f_v) {
			cout << "interface_algebra::worker "
					"before NT.do_extended_gcd" << endl;
		}
		NT.do_extended_gcd(extended_gcd_a, extended_gcd_b, verbose_level);
		if (f_v) {
			cout << "interface_algebra::worker "
					"after NT.do_extended_gcd" << endl;
		}
	}
	else if (f_power_mod) {

		algebra::number_theory::number_theory_domain NT;

		algebra::ring_theory::longinteger_object a;
		algebra::ring_theory::longinteger_object k;
		algebra::ring_theory::longinteger_object n;

		a.create_from_base_10_string(power_mod_a);
		k.create_from_base_10_string(power_mod_k);
		n.create_from_base_10_string(power_mod_n);

		if (f_v) {
			cout << "interface_algebra::worker "
					"before NT.do_power_mod" << endl;
		}
		NT.do_power_mod(a, k, n, verbose_level);
		if (f_v) {
			cout << "interface_algebra::worker "
					"after NT.do_power_mod" << endl;
		}
	}
	else if (f_square_root) {

		algebra::number_theory::number_theory_domain NT;

		if (f_v) {
			cout << "interface_algebra::worker "
					"before NT.square_root" << endl;
		}
		NT.square_root(square_root_number, verbose_level);
		if (f_v) {
			cout << "interface_algebra::worker "
					"after NT.square_root" << endl;
		}
	}
	else if (f_square_root_mod) {

		algebra::number_theory::number_theory_domain NT;

		if (f_v) {
			cout << "interface_algebra::worker "
					"before NT.square_root_mod" << endl;
		}
		NT.square_root_mod(square_root_mod_a, square_root_mod_m, verbose_level);
		if (f_v) {
			cout << "interface_algebra::worker "
					"after NT.square_root_mod" << endl;
		}
	}

	else if (f_all_square_roots_mod_n) {

		algebra::number_theory::number_theory_domain NT;
		vector<long int> S;
		int i;

		if (f_v) {
			cout << "interface_algebra::worker "
					"before NT.all_square_roots_mod_n_by_exhaustive_search_lint" << endl;
		}
		NT.all_square_roots_mod_n_by_exhaustive_search_lint(
				all_square_roots_mod_n_a,
				all_square_roots_mod_n_n,
				S,
				verbose_level);
		if (f_v) {
			cout << "interface_algebra::worker "
					"after NT.all_square_roots_mod_n_by_exhaustive_search_lint" << endl;
		}

		cout << "We found " << S.size() << " square roots of "
				<< all_square_roots_mod_n_a << " mod " << all_square_roots_mod_n_n << endl;
		cout << "They are:" << endl;
		for (i = 0; i < S.size(); i++) {
			cout << i << " : " << S[i] << endl;
		}
	}

	else if (f_count_subprimitive) {

		algebra::basic_algebra::algebra_global Algebra;

		if (f_v) {
			cout << "interface_algebra::worker "
					"before Algebra.count_subprimitive" << endl;
		}
		Algebra.count_subprimitive(
				count_subprimitive_Q_max,
				count_subprimitive_H_max);
		if (f_v) {
			cout << "interface_algebra::worker "
					"after Algebra.count_subprimitive" << endl;
		}
	}
#if 0
	else if (f_search_for_primitive_polynomial_in_range) {

		ring_theory::ring_theory_global R;

		R.do_search_for_primitive_polynomial_in_range(
				p_min, p_max, deg_min, deg_max,
				verbose_level);
	}
#endif

	else if (f_order_of_q_mod_n) {

		algebra::basic_algebra::algebra_global Algebra;

		if (f_v) {
			cout << "interface_algebra::worker "
					"before Algebra.order_of_q_mod_n" << endl;
		}
		Algebra.order_of_q_mod_n(
				order_of_q_mod_n_q,
				order_of_q_mod_n_n_min,
				order_of_q_mod_n_n_max,
				verbose_level);
		if (f_v) {
			cout << "interface_algebra::worker "
					"after Algebra.order_of_q_mod_n" << endl;
		}

	}
	else if (f_eulerfunction_interval) {

		algebra::number_theory::number_theory_domain NT;

		if (f_v) {
			cout << "interface_algebra::worker "
					"before NT.do_eulerfunction_interval" << endl;
		}
		NT.do_eulerfunction_interval(
				eulerfunction_interval_n_min,
				eulerfunction_interval_n_max,
				verbose_level);
		if (f_v) {
			cout << "interface_algebra::worker "
					"after NT.do_eulerfunction_interval" << endl;
		}

	}
	else if (f_jacobi) {

		algebra::number_theory::number_theory_domain NT;

		if (f_v) {
			cout << "interface_algebra::worker "
					"before NT.do_jacobi" << endl;
		}
		NT.do_jacobi(jacobi_top, jacobi_bottom, verbose_level);
		if (f_v) {
			cout << "interface_algebra::worker "
					"after NT.do_jacobi" << endl;
		}
	}
	else if (f_Chinese_remainders) {

		algebra::number_theory::number_theory_domain NT;

		if (f_v) {
			cout << "interface_algebra::worker "
					"before NT.Chinese_remainders_text" << endl;
		}
		NT.Chinese_remainders_text(
				Chinese_remainders_R,
				Chinese_remainders_M,
				verbose_level);
		if (f_v) {
			cout << "interface_algebra::worker "
					"before NT.Chinese_remainders_text" << endl;
		}

	}
	else if (f_draw_mod_n) {
		miscellaneous::graphics::plot_tools PT;


		if (f_v) {
			cout << "interface_algebra::worker "
					"before PT.draw_something" << endl;
		}
		PT.draw_something(
				Draw_mod_n_description,
				Draw_mod_n_options,
				verbose_level);
		if (f_v) {
			cout << "interface_algebra::worker "
					"after PT.draw_something" << endl;
		}
	}


	// Section 10.1
	// TABLES/interface_algebra.csv


	else if (f_power_function_mod_n) {

		algebra::basic_algebra::algebra_global Algebra;

		if (f_v) {
			cout << "interface_algebra::worker "
					"before Algebra.power_function_mod_n" << endl;
		}
		Algebra.power_function_mod_n(
				power_function_mod_n_k, power_function_mod_n_n,
				verbose_level);
		if (f_v) {
			cout << "interface_algebra::worker "
					"after Algebra.power_function_mod_n" << endl;
		}

	}


#if 0
	else if (f_all_rational_normal_forms) {

		layer5_applications::apps_algebra::rational_normal_form Rational_normal_form;

		algebra::field_theory::finite_field *F;

		F = Get_finite_field(all_rational_normal_forms_finite_field_label);

		if (f_v) {
			cout << "interface_algebra::worker "
					"before Rational_normal_form.make_classes_GL" << endl;
		}

		Rational_normal_form.make_classes_GL(
				F, all_rational_normal_forms_d,
				false /* f_no_eigenvalue_one */,
				verbose_level);

		if (f_v) {
			cout << "interface_algebra::worker "
					"after Rational_normal_form.make_classes_GL" << endl;
		}



	}
#endif

	else if (f_compute_rational_normal_form) {

		//apps_algebra::algebra_global_with_action Algebra;
		int *matrix_data;
		int sz;

		algebra::field_theory::finite_field *F;

		F = Get_finite_field(compute_rational_normal_form_field_label);

		Int_vec_scan(compute_rational_normal_form_data, matrix_data, sz);

		if (sz != compute_rational_normal_form_d * compute_rational_normal_form_d) {
			cout << "interface_algebra::worker matrix size incorrect" << endl;
			exit(1);
		}

		int d;
		int *Basis;
		int *Rational_normal_form;

		d = compute_rational_normal_form_d;
		Basis = NEW_int(d * d);
		Rational_normal_form = NEW_int(d * d);

		actions::action_global Action_global;

		actions::action *A;
		algebra::ring_theory::longinteger_object Go;
		data_structures_groups::vector_ge *nice_gens;


		A = NEW_OBJECT(actions::action);
		if (f_v) {
			cout << "interface_algebra::worker "
					"before A->Known_groups->init_projective_group" << endl;
		}
		A->Known_groups->init_projective_group(
				d /* n */, F,
				false /* f_semilinear */,
				true /* f_basis */,
				true /* f_init_sims */,
				nice_gens,
				0 /*verbose_level*/);
		if (f_v) {
			cout << "interface_algebra::worker "
					"after A->Known_groups->init_projective_group" << endl;
		}

		FREE_OBJECT(nice_gens);

		A->print_base();
		A->group_order(Go);



		if (f_v) {
			cout << "interface_algebra::worker "
					"before Action_global.rational_normal_form" << endl;
		}
		Action_global.rational_normal_form(
				A,
				//compute_rational_normal_form_data,
				matrix_data,
				Basis, Rational_normal_form,
				verbose_level);
#if 0
		Algebra.compute_rational_normal_form(
				F, compute_rational_normal_form_d,
				matrix_data,
				Basis, Rational_normal_form,
				verbose_level);
#endif
		if (f_v) {
			cout << "interface_algebra::worker "
					"after Action_global.rational_normal_form" << endl;
		}

		if (f_v) {
			cout << "gl_classes::identify_matrix "
					"Basis = " << endl;
			Int_matrix_print(Basis, d, d);
			cout << "gl_classes::identify_matrix "
					"Rational_normal_form = " << endl;
			Int_matrix_print(Rational_normal_form, d, d);
		}

		FREE_OBJECT(A);

		FREE_int(matrix_data);
		FREE_int(Basis);
		FREE_int(Rational_normal_form);

	}

	else if (f_eigenstuff) {


		layer5_applications::apps_algebra::rational_normal_form Rational_normal_form;
		int *data;
		int sz;
		algebra::field_theory::finite_field *F;


		F = Get_finite_field(eigenstuff_finite_field_label);

		Int_vec_scan(eigenstuff_coeffs, data, sz);

		if (sz != eigenstuff_n * eigenstuff_n) {
			cout << "sz != eigenstuff_n * eigenstuff_n" << endl;
			exit(1);
		}

		if (f_v) {
			cout << "interface_algebra::worker "
					"before Rational_normal_form.do_eigenstuff" << endl;
		}
		Rational_normal_form.do_eigenstuff(F, eigenstuff_n, data, verbose_level);
		if (f_v) {
			cout << "interface_algebra::worker "
					"after Rational_normal_form.do_eigenstuff" << endl;
		}

	}

	else if (f_smith_normal_form) {


		if (f_v) {
			cout << "interface_algebra::worker f_smith_normal_form" << endl;
		}

		algebra::basic_algebra::algebra_global Algebra;
		int *A;
		int m, n;

		Get_matrix(smith_normal_form_matrix, A, m, n);

		miscellaneous::data_structures::int_matrix *M;
		miscellaneous::data_structures::int_matrix *P;
		miscellaneous::data_structures::int_matrix *Pv;
		miscellaneous::data_structures::int_matrix *Q;
		miscellaneous::data_structures::int_matrix *Qv;

		if (f_v) {
			cout << "interface_algebra::worker "
					"before Algebra.smith_normal_form" << endl;
		}
		Algebra.smith_normal_form(
					A, m, n, smith_normal_form_matrix,
					M, P, Pv, Q, Qv,
					verbose_level);
		if (f_v) {
			cout << "interface_algebra::worker "
					"after Algebra.smith_normal_form" << endl;
		}


		cout << "M=" << endl;
		M->print();

		cout << "P=" << endl;
		P->print();

		cout << "Q=" << endl;
		Q->print();


#if 0
		typed_objects::discreta_matrix M;
		typed_objects::discreta_matrix P, Pv, Q, Qv;
		int i, j, a;
		number_theory::number_theory_domain NT;

		M.m_mn(m, n);
		for (i = 0; i < m; i++) {
			for (j = 0; j < n; j++) {
				a = A[i * n + j];
				M.m_iji(i, j, a);
			}
		}

		if (f_v) {
			cout << "M=" << endl;
			cout << M << endl;
		}

		M.smith_normal_form(
				P, Pv,
				Q, Qv,
				verbose_level);
		if (f_v) {
			cout << "interface_algebra::worker M = " << endl;
			cout << M << endl;
			cout << "interface_algebra::worker P = " << endl;
			cout << P << endl;
			cout << "interface_algebra::worker Pv = " << endl;
			cout << Pv << endl;
			cout << "interface_algebra::worker Q = " << endl;
			cout << Q << endl;
			cout << "interface_algebra::worker Qv = " << endl;
			cout << Qv << endl;
		}
#endif

	}


	else if (f_smith_normal_form_from_the_left_only) {


		if (f_v) {
			cout << "interface_algebra::worker f_smith_normal_form_from_the_left_only" << endl;
		}

		algebra::basic_algebra::algebra_global Algebra;
		int *A;
		int m, n;

		Get_matrix(smith_normal_form_from_the_left_only_matrix, A, m, n);

		miscellaneous::data_structures::int_matrix *M;
		miscellaneous::data_structures::int_matrix *P;
		miscellaneous::data_structures::int_matrix *Pv;

		if (f_v) {
			cout << "interface_algebra::worker "
					"before Algebra.smith_normal_form_from_the_left_only" << endl;
		}
		Algebra.smith_normal_form_from_the_left_only(
					A, m, n, smith_normal_form_matrix,
					M, P, Pv,
					verbose_level);
		if (f_v) {
			cout << "interface_algebra::worker "
					"after Algebra.smith_normal_form_from_the_left_only" << endl;
		}


		cout << "M=" << endl;
		M->print();

		cout << "P=" << endl;
		P->print();

		cout << "Pv=" << endl;
		Pv->print();


		algebra::ring_theory::ring_theory_global Ring_theory_global;

		miscellaneous::data_structures::int_matrix *C;

		if (f_v) {
			cout << "interface_algebra::worker "
					"before Ring_theory_global.multiply_int_matrices" << endl;
		}
		Ring_theory_global.multiply_int_matrices(
				Pv,
				M,
				C,
				verbose_level);
		if (f_v) {
			cout << "interface_algebra::worker "
					"after Ring_theory_global.multiply_int_matrices" << endl;
		}

		cout << "C=Pv*M" << endl;
		C->print();

	}



	// representation theory:
	else if (f_character_table_symmetric_group) {

		layer5_applications::apps_algebra::algebra_global_with_action A;

		A.do_character_table_symmetric_group(
				character_table_symmetric_group_n,
				verbose_level);

	}
	else if (f_young_symmetrizer) {
		layer5_applications::apps_algebra::algebra_global_with_action Algebra;

		Algebra.young_symmetrizer(young_symmetrizer_n, verbose_level);
	}

	else if (f_young_symmetrizer_sym_4) {
		layer5_applications::apps_algebra::algebra_global_with_action Algebra;

		Algebra.young_symmetrizer_sym_4(verbose_level);
	}


	// global group theory:
	else if (f_make_A5_in_PSL_2_q) {

		group_constructions::group_constructions_global Group_constructions_global;

		Group_constructions_global.A5_in_PSL_(
				make_A5_in_PSL_2_q_q, verbose_level);

	}

	else if (f_order_of_group_Anq) {

		if (f_v) {
			cout << "-order_of_group_Anq " << order_of_group_Anq_n << " "
				<< order_of_group_Anq_q << endl;
		}

		algebra::ring_theory::longinteger_domain L;
		algebra::ring_theory::longinteger_object a;

		L.create_order_of_group_Anq(
				a, order_of_group_Anq_n, order_of_group_Anq_q, verbose_level - 1);

		cout << "order of A(" << order_of_group_Anq_n << "," << order_of_group_Anq_q << ") = " << a << endl;

	}

	else if (f_order_of_group_Bnq) {

		if (f_v) {
			cout << "-order_of_group_Bnq " << order_of_group_Bnq_n << " "
				<< order_of_group_Bnq_q << endl;
		}

		algebra::ring_theory::longinteger_domain L;
		algebra::ring_theory::longinteger_object a;

		L.create_order_of_group_Bnq(
				a, order_of_group_Bnq_n, order_of_group_Bnq_q, verbose_level - 1);

		cout << "order of B(" << order_of_group_Bnq_n << "," << order_of_group_Bnq_q << ") = " << a << endl;

	}

	else if (f_order_of_group_Dnq) {

		if (f_v) {
			cout << "-order_of_group_Dnq " << order_of_group_Dnq_n << " "
				<< order_of_group_Dnq_q << endl;
		}

		algebra::ring_theory::longinteger_domain L;
		algebra::ring_theory::longinteger_object a;

		L.create_order_of_group_Dnq(
				a, order_of_group_Dnq_n, order_of_group_Dnq_q, verbose_level - 1);

		cout << "order of D(" << order_of_group_Dnq_n << "," << order_of_group_Dnq_q << ") = " << a << endl;

	}

	else if (f_boolean_function_as_polynomial)  {


		algebra::basic_algebra::algebra_global Algebra;

		int *func;
		int len;

		if (f_v) {
			cout << "interface_algebra::worker "
					"input = " << boolean_function_as_polynomial_text << endl;
		}
		Get_int_vector_from_label(
				boolean_function_as_polynomial_text,
				func, len, 0 /* verbose_level */);


		string s;

		s = Algebra.compute_polynomial_representation_boolean_text(
				func,
				boolean_function_as_polynomial_nb_variables,
				verbose_level);
		// input: func[Q] where Q = 2^n

		cout << "The polynomial representation is " << endl;
		cout << s << endl;

		miscellaneous::orbiter_kernel_system::file_io Fio;

		string fname;

		fname = boolean_function_as_polynomial_text + "_polynomial_representation.txt";
		{
			ofstream ost(fname);

			ost << s << endl;
		}

		if (f_v) {
			cout << "interface_algebra::worker "
					"Written file " << fname << " of size "
					<< Fio.file_size(fname) << endl;
		}


	}


	if (f_v) {
		cout << "interface_algebra::worker done" << endl;
	}

}







}}}



