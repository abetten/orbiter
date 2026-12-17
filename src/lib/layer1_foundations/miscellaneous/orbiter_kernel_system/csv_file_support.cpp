/*
 * csv_file_support.cpp
 *
 *  Created on: Jul 18, 2023
 *      Author: betten
 */




#include "../../foundations.h"

using namespace std;



namespace orbiter {
namespace layer1_foundations {
namespace miscellaneous {
namespace orbiter_kernel_system {


csv_file_support::csv_file_support()
{
	Record_birth();
	Fio = NULL;
}

csv_file_support::~csv_file_support()
{
	Record_death();

}

void csv_file_support::init(
		file_io *Fio)
{
	csv_file_support::Fio = Fio;
}


int csv_file_support::read_column_and_count_nb_sets(
		std::string &fname, std::string &col_label,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::read_column_and_count_nb_sets "
				"reading file " << fname << endl;
	}
	if (Fio->file_size(fname) <= 0) {
		cout << "csv_file_support::read_column_and_count_nb_sets file " << fname
			<< " does not exist or is empty" << endl;
		cout << "file_size(fname)=" << Fio->file_size(fname) << endl;
		exit(1);
	}

	int nb_sets;

	{
		data_structures::spreadsheet S;
		int idx;

		S.read_spreadsheet(fname, 0/*verbose_level - 1*/);

		idx = S.find_column(col_label);
		if (idx == -1) {
			cout << "csv_file_support::read_column_and_count_nb_sets "
					"cannot find column " << col_label << endl;
			exit(1);
		}
		nb_sets = S.nb_rows - 1;

	}
	if (f_v) {
		cout << "csv_file_support::read_column_and_count_nb_sets "
				"The file " << fname << " has nb_sets = " << nb_sets << endl;
	}

	return nb_sets;
}


void csv_file_support::read_column_as_set_of_sets(
		std::string &fname, std::string &col_label,
		data_structures::set_of_sets *&SoS,
		int verbose_level)
// previously read_column_and_parse
{
	int f_v = (verbose_level >= 1);
	int f_vv = (verbose_level >= 2);

	if (f_v) {
		cout << "csv_file_support::read_column_as_set_of_sets "
				"reading file " << fname << endl;
	}
	if (Fio->file_size(fname) <= 0) {
		cout << "csv_file_support::read_column_as_set_of_sets file " << fname
			<< " does not exist or is empty" << endl;
		cout << "file_size(fname)=" << Fio->file_size(fname) << endl;
		exit(1);
	}
	{
		data_structures::spreadsheet S;
		data_structures::string_tools ST;
		int idx;
		int nb_sets;
		int i;

		S.read_spreadsheet(fname, 0/*verbose_level - 1*/);

		idx = S.find_column(col_label);
		if (idx == -1) {
			cout << "csv_file_support::read_column_as_set_of_sets "
					"cannot find column " << col_label << endl;
			exit(1);
		}
		nb_sets = S.nb_rows - 1;

		int underlying_set_size = INT_MAX;

		SoS = NEW_OBJECT(data_structures::set_of_sets);

		SoS->init_simple(underlying_set_size,
				nb_sets, verbose_level);

		for (i = 0; i < nb_sets; i++) {

			if (f_vv) {
				cout << "csv_file_support::read_column_as_set_of_sets "
						"i= " << i << " / " << nb_sets << endl;
			}


			string str1, str2;
			long int *set;
			int sz;

			S.get_string(str1, i + 1, idx);

			if (f_vv) {
				cout << "csv_file_support::read_column_as_set_of_sets "
						"str1 = " << str1 << endl;
			}

			ST.drop_quotes(
				str1, str2);

			if (f_vv) {
				cout << "csv_file_support::read_column_as_set_of_sets "
						"str2 = " << str2 << endl;
			}

			Lint_vec_scan(str2, set, sz);

			if (f_vv) {
				cout << "csv_file_support::read_column_as_set_of_sets "
						"str = ";
				Lint_vec_print(cout, set, sz);
				cout << endl;
			}
			SoS->Sets[i] = set;
			SoS->Set_size[i] = sz;

		}
	}
	if (f_v) {
		cout << "csv_file_support::read_column_as_set_of_sets done" << endl;
	}

}


void csv_file_support::join_columns(
		std::string &fname,
		std::string &col1_label, std::string &col2_label,
		data_structures::set_of_sets *&SoS,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::join_columns "
				"reading file " << fname << endl;
	}

	data_structures::set_of_sets *SoS1;
	data_structures::set_of_sets *SoS2;
	int underlying_set_size;


	read_column_as_set_of_sets(
			fname, col1_label,
			SoS1,
			verbose_level);
	read_column_as_set_of_sets(
			fname, col2_label,
			SoS2,
			verbose_level);

	int nb_sets;

	nb_sets = SoS1->nb_sets;

	underlying_set_size = MAXIMUM(SoS1->underlying_set_size, SoS2->underlying_set_size);
	if (SoS1->nb_sets != SoS2->nb_sets) {
		cout << "csv_file_support::join_columns SoS1->nb_sets != SoS2->nb_sets" << endl;
		exit(1);
	}

	if (!SoS1->has_constant_size_property()) {
		cout << "csv_file_support::join_columns !SoS1->has_constant_size_property()" << endl;
		exit(1);
	}
	if (!SoS2->has_constant_size_property()) {
		cout << "csv_file_support::join_columns !SoS2->has_constant_size_property()" << endl;
		exit(1);
	}

	int sz1, sz2, sz;
	sz1 = SoS1->get_constant_size();
	sz2 = SoS2->get_constant_size();
	sz = sz1 + sz2;

	SoS = NEW_OBJECT(data_structures::set_of_sets);
	SoS->init_basic_constant_size(underlying_set_size, SoS1->nb_sets, sz, verbose_level - 2);

	int i;

	for (i = 0; i < nb_sets; i++) {
		Lint_vec_copy(SoS1->Sets[i], SoS->Sets[i], sz1);
		Lint_vec_copy(SoS2->Sets[i], SoS->Sets[i] + sz1, sz2);
	}

	FREE_OBJECT(SoS1);
	FREE_OBJECT(SoS2);


	if (f_v) {
		cout << "csv_file_support::join_columns done" << endl;
	}
}






void csv_file_support::write_table_of_strings(
		std::string &fname,
		int nb_rows, int nb_cols, std::string *Table,
		std::string &headings,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::write_table_of_strings "
				"fname = "<< fname << endl;
	}


	{
		ofstream f(fname);
		int i, j;

		f << "Row," << headings;
		f << endl;
		for (i = 0; i < nb_rows; i++) {
			f << i;

			for (j = 0; j < nb_cols; j++) {
				f << "," << Table[i * nb_cols + j];
			}
			f << endl;
		}
		f << "END" << endl;
	}


	if (f_v) {
		cout << "Written file " << fname << " of size " << Fio->file_size(fname) << endl;
	}

	if (f_v) {
		cout << "csv_file_support::write_table_of_strings done" << endl;
	}
}

void csv_file_support::write_table_of_strings_with_headings(
		std::string &fname,
		int nb_rows, int nb_cols, std::string *Table,
		std::string *Row_headings,
		std::string *Col_headings,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::write_table_of_strings_with_headings "
				"fname = "<< fname << endl;
	}


	{
		ofstream f(fname);
		int i, j;

		f << "Row";
		for (j = 0; j < nb_cols; j++) {
			f << "," << Col_headings[j];
		}
		f << endl;


		for (i = 0; i < nb_rows; i++) {
			f << i << "," << Row_headings[i];

			for (j = 0; j < nb_cols; j++) {
				f << "," << Table[i * nb_cols + j];
			}
			f << endl;
		}
		f << "END" << endl;
	}


	if (f_v) {
		cout << "Written file " << fname << " of size " << Fio->file_size(fname) << endl;
	}

	if (f_v) {
		cout << "csv_file_support::write_table_of_strings_with_headings done" << endl;
	}
}

void csv_file_support::write_table_of_strings_with_col_headings(
		std::string &fname,
		int nb_rows, int nb_cols, std::string *Table,
		std::string *Col_headings,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::write_table_of_strings_with_col_headings "
				"fname = "<< fname << endl;
	}


	{
		ofstream f(fname);
		int i, j;

		f << "Row";
		for (j = 0; j < nb_cols; j++) {
			f << "," << Col_headings[j];
		}
		f << endl;


		for (i = 0; i < nb_rows; i++) {
			f << i;

			for (j = 0; j < nb_cols; j++) {
				f << "," << Table[i * nb_cols + j];
			}
			f << endl;
		}
		f << "END" << endl;
	}


	if (f_v) {
		cout << "Written file " << fname << " of size " << Fio->file_size(fname) << endl;
	}

	if (f_v) {
		cout << "csv_file_support::write_table_of_strings_with_col_headings done" << endl;
	}
}





void csv_file_support::read_table_of_strings_and_drop_quotes(
		std::string &fname, std::string *&col_label,
		std::string *&Table, int &m, int &n,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::read_table_of_strings_and_drop_quotes "
				"reading file " << fname << endl;
	}

	read_table_of_strings(
			fname, col_label,
			Table, m, n,
			verbose_level);

	data_structures::string_tools ST;
	int i, j;

	for (i = 0; i < m; i++) {
		for (j = 0; j < n; j++) {
			string s1, s2;

			s1 = Table[i * n + j];
			ST.drop_quotes(s1, s2);
			Table[i * n + j] = s2;
		}
	}


	if (f_v) {
		cout << "csv_file_support::read_table_of_strings_and_drop_quotes done" << endl;
	}
}

void csv_file_support::read_table_of_strings(
		std::string &fname, std::string *&col_label,
		std::string *&Table, int &m, int &n,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::read_table_of_strings "
				"reading file " << fname << endl;
	}
	if (Fio->file_size(fname) <= 0) {
		cout << "csv_file_support::read_table_of_strings file " << fname
			<< " does not exist or is empty" << endl;
		cout << "file_size(fname)=" << Fio->file_size(fname) << endl;
		exit(1);
	}
	{
		data_structures::spreadsheet S;
		data_structures::string_tools ST;
		int i, j;

		S.read_spreadsheet(fname, 0/*verbose_level - 1*/);

		m = S.nb_rows - 1;
		n = S.nb_cols - 1;
		col_label = new std::string[n];
		Table = new std::string [m * n];
		for (j = 0; j < n; j++) {
			col_label[j] = S.get_entry_ij(
						0, 1 + j);
		}
		for (i = 0; i < m; i++) {
			for (j = 0; j < n; j++) {
				Table[i * n + j] = S.get_entry_ij(
							1 + i, 1 + j);
			}
		}
	}
}


void csv_file_support::read_column_of_strings(
		std::string &fname, std::string &col_label,
		std::string *&Column, int &len,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::read_table_of_strings "
				"reading file " << fname << endl;
	}

	std::string *Col_label;
	std::string *Table;
	int m, n;

	read_table_of_strings(
			fname, Col_label,
			Table, m, n,
			verbose_level);

	int j;

	for (j = 0; j < n; j++) {
		if (Col_label[j] == col_label) {
			break;
		}
	}
	if (j == n) {
		cout << "csv_file_support::read_column_of_strings "
				"did not find column with label " << col_label << endl;
		exit(1);
	}

	int i;

	len = m;
	Column = new string[len];
	for (i = 0; i < len; i++) {
		Column[i] = Table[i * n + j];
	}

	delete [] Table;
	delete [] Col_label;

	if (f_v) {
		cout << "csv_file_support::read_table_of_strings done" << endl;
	}
}

void csv_file_support::read_table_of_strings_as_matrix(
		std::string &fname, std::string &col_label,
		int *&M, int &m, int &n, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::read_table_of_strings_as_matrix "
				"reading file " << fname << endl;
	}

	data_structures::string_tools ST;

	int i;


	std::string *Column;
	int len;

	if (f_v) {
		cout << "csv_file_support::read_table_of_strings_as_matrix "
				"before read_column_of_strings" << endl;
	}
	read_column_of_strings(
			fname, col_label,
			Column, len,
			verbose_level);

	if (f_v) {
		cout << "csv_file_support::read_table_of_strings_as_matrix "
				"after read_column_of_strings" << endl;
	}

	m = len;

	if (m == 0) {
		M = NEW_int(1);
		n = 0;
	}
	else {
		{
			int *data;
			Int_vec_scan(Column[0], data, n);
			FREE_int(data);
		}

		M = NEW_int(m * n);
		for (i = 0; i < m; i++) {
			std::string s;

			ST.drop_quotes(
					Column[i], s);
			Column[i] = s;
		}
		{
			int *data;
			Int_vec_scan(Column[0], data, n);
			Int_vec_copy(data, M + i * n, n);
			FREE_int(data);
		}
	}

	delete [] Column;

	if (f_v) {
		cout << "csv_file_support::read_table_of_strings_as_matrix "
				"done" << endl;
	}

}

void csv_file_support::read_csv_file_and_get_column(
		std::string &fname, std::string &col_header,
		long int *&Data, int &data_size, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::read_csv_file_and_get_column" << endl;
		cout << "csv_file_support::read_csv_file_and_get_column fname = " << fname << endl;
		cout << "csv_file_support::read_csv_file_and_get_column col_header = " << col_header << endl;
	}

	data_structures::string_tools ST;

	std::string *col_labels;
	std::string *Table;
	int m, n;

	read_table_of_strings(
			fname, col_labels,
			Table, m, n,
			verbose_level);

	int i, j;

	for (j = 0; j < n; j++) {
		if (col_labels[j] == col_header) {
			break;
		}
	}
	if (j == n) {
		cout << "csv_file_support::read_csv_file_and_get_column "
				"did not find column heading " << col_header << endl;
		exit(1);
	}

	data_size = m;
	Data = NEW_lint(m);
	for (i = 0; i < m; i++) {
		cout << "row << " << i << " / " << m << " reading " << Table[i * n + j] << endl;

		std::string s;

		ST.drop_quotes(
				Table[i * n + j], s);


		Data[i] = std::stol(s, NULL, 10);
	}

#if 0
	data_structures::tally T;

	T.init_lint(Data, m, true, 0);
	cout << "tally:" << endl;
	T.print(true);
	cout << endl;


	data_structures::set_of_sets *SoS;
	int *types;
	int nb_types;
	int i;

	SoS = T.get_set_partition_and_types(
			types, nb_types, verbose_level);

	cout << "fibers:" << endl;
	for (i = 0; i < nb_types; i++) {
		cout << i << " : " << types[i] << " : ";
		Lint_vec_print(cout, SoS->Sets[i], SoS->Set_size[i]);
		cout << endl;
	}

	//cout << "set partition:" << endl;
	//SoS->print_table();
#endif

	delete [] Table;

	if (f_v) {
		cout << "csv_file_support::read_csv_file_and_get_column done" << endl;
	}
}


void csv_file_support::collect_stats(
		std::string &fname_mask,
		std::string &fname_out,
		int from, int last, int step,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::collect_stats" << endl;
	}

	data_structures::string_tools ST;
	int h, j;

	int N;
	int *Data;
	int nb_sol_total = 0;

	for (h = 0, j = from; j < last; j += step, h++) {
	}
	N = h;

	Data = NEW_int(N);

	for (h = 0, j = from; j < last; j += step, h++) {

		std::string fname;

		fname = ST.printf_d(
			fname_mask, j);

		{

			if (f_v) {
				cout << "csv_file_support::collect_stats "
						"file " << fname << endl;
			}

			Data[h] = Fio->count_number_of_data_lines_in_spreadsheet(
					fname, 0 /* verbose_level */);

			if (Data[h] == -1) {
				cout << "csv_file_support::collect_stats "
						"cannot open the file " << fname << endl;
				exit(1);
			}

			nb_sol_total += Data[h];

		}



	}

	if (f_v) {
		cout << "csv_file_support::collect_stats "
				"nb_sol_total = " << nb_sol_total << endl;
	}

	std::string *Table;
	int nb_rows, nb_cols;

	nb_rows = N;
	nb_cols = 2;

	Table = new string [nb_rows * nb_cols];

	for (h = 0, j = from; j < last; j += step, h++) {
		Table[h * nb_cols + 0] = std::to_string(j);
		Table[h * nb_cols + 1] = std::to_string(Data[h]);
	}

	std::string headings;

	headings = "case,nb_sol";

	write_table_of_strings(
			fname_out,
			nb_rows, nb_cols, Table,
			headings,
			verbose_level);

	if (f_v) {
		cout << "Written file " << fname_out << " of size "
			<< Fio->file_size(fname_out) << endl;
	}

	delete [] Table;

	FREE_int(Data);

	if (f_v) {
		cout << "csv_file_support::collect_stats done" << endl;
	}

}


void csv_file_support::append_column_of_int(
		std::string &fname,
		std::string &fname_out,
		int *Data, int data_sz,
		std::string &new_col_label,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::append_column_of_int "
				"reading file " << fname << endl;
	}


	std::string *col_labels;
	std::string *Table;
	int m, n;

	read_table_of_strings(
			fname, col_labels,
			Table, m, n,
			verbose_level);

	if (f_v) {
		cout << "csv_file_support::append_column_of_int "
				"nb_rows = " << m << endl;
	}

	if (m != data_sz) {
		cout << "csv_file_support::append_column_of_int "
				"m != data_sz" << endl;
		exit(1);
	}

	std::string *Table_out;
	std::string *Col_headings;
	int nb_rows = m;
	int nb_cols = n + 1;
	int i, j;

	Table_out = new std::string[nb_rows * nb_cols];
	for (i = 0; i < nb_rows; i++) {
		for (j = 0; j < n; j++) {
			Table_out[i * nb_cols + j] = Table[i * n + j];
		}
		Table_out[i * nb_cols + n] = std::to_string(Data[i]);
	}

	Col_headings = new std::string[nb_cols];
	for (j = 0; j < n; j++) {
		Col_headings[j] = col_labels[j];
	}
	Col_headings[n] = new_col_label;

	miscellaneous::data_structures::string_tools ST;

	fname_out = fname;

	ST.chop_off_extension(fname_out);

	fname_out += "_append.csv";

	write_table_of_strings_with_col_headings(
			fname_out,
			nb_rows, nb_cols, Table_out,
			Col_headings,
			verbose_level);

	delete [] Table;
	delete [] col_labels;
	delete [] Table_out;
	delete [] Col_headings;

	if (f_v) {
		cout << "csv_file_support::append_column_of_int done" << endl;
	}
}


void csv_file_support::append_column_of_int_from_set_of_sets(
		std::string &fname,
		std::string &fname_out,
		miscellaneous::data_structures::set_of_sets_lint *SoS,
		std::string &new_col_label,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::append_column_of_int_from_set_of_sets "
				"file " << fname << endl;
	}

	std::string *Table_out;
	std::string *Col_headings;
	int nb_rows;
	int nb_cols;
	int idx_new_col;

	if (Fio->file_size(fname) <= 0) {

		if (f_v) {
			cout << "csv_file_support::append_column_of_int_from_set_of_sets "
					" file " << fname << " is empty" << endl;
		}

		nb_rows = SoS->nb_sets;
		nb_cols = 1;


		Table_out = new std::string[nb_rows * nb_cols];

		Col_headings = new std::string[nb_cols];
		idx_new_col = 0;

	}
	else {

		if (f_v) {
			cout << "csv_file_support::append_column_of_int_from_set_of_sets "
					"reading file " << fname << endl;
		}

		std::string *col_labels;
		std::string *Table;
		int m, n;

		read_table_of_strings(
				fname, col_labels,
				Table, m, n,
				verbose_level);

		if (f_v) {
			cout << "csv_file_support::append_column_of_int_from_set_of_sets "
					"nb_rows = " << m << endl;
		}

		if (m != SoS->nb_sets) {
			cout << "csv_file_support::append_column_of_int_from_set_of_sets "
					"m != SoS->nb_sets" << endl;
			exit(1);
		}

		nb_rows = m;
		nb_cols = n + 1;
		int i, j;

		Table_out = new std::string[nb_rows * nb_cols];
		for (i = 0; i < nb_rows; i++) {
			for (j = 0; j < n; j++) {
				Table_out[i * nb_cols + j] = Table[i * n + j];
			}
		}
		idx_new_col = n;

		Col_headings = new std::string[nb_cols];
		for (j = 0; j < n; j++) {
			Col_headings[j] = col_labels[j];
		}

		delete [] Table;
		delete [] col_labels;

	}

	int i;

	for (i = 0; i < nb_rows; i++) {
		Table_out[i * nb_cols + idx_new_col] = "\"" + SoS->stringify_set(i) + "\"";
	}

	Col_headings[idx_new_col] = new_col_label;

	miscellaneous::data_structures::string_tools ST;

	fname_out = fname;

	ST.chop_off_extension(fname_out);

	fname_out += "_append.csv";

	write_table_of_strings_with_col_headings(
			fname_out,
			nb_rows, nb_cols, Table_out,
			Col_headings,
			verbose_level);

	delete [] Table_out;
	delete [] Col_headings;

	if (f_v) {
		cout << "csv_file_support::append_column_of_int_from_set_of_sets done" << endl;
	}
}


void csv_file_support::write_STL_lint_vec(
		std::string &fname_out,
		std::vector<long int> &Gens,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::write_STL_lint_vec "
				"writing file " << fname_out << endl;
	}


	int h;
	std::string *Table;
	int nb_rows, nb_cols;

	nb_rows = Gens.size();
	nb_cols = 2;

	Table = new string [nb_rows * nb_cols];

	for (h = 0; h < nb_rows; h++) {
		Table[h * nb_cols + 0] = std::to_string(h);
		Table[h * nb_cols + 1] = std::to_string(Gens[h]);
	}

	std::string headings;

	headings = "case,number";

	write_table_of_strings(
			fname_out,
			nb_rows, nb_cols, Table,
			headings,
			verbose_level);

	if (f_v) {
		cout << "Written file " << fname_out << " of size "
			<< Fio->file_size(fname_out) << endl;
	}

	delete [] Table;


	if (f_v) {
		cout << "csv_file_support::write_STL_lint_vec done" << endl;
	}

}







void csv_file_support::int_vec_write_csv(
		int *v, int len,
	std::string &fname, std::string &label)
{
	int i;

	{
		ofstream f(fname);

		f << "Case," << label << endl;
		for (i = 0; i < len; i++) {
			f << i << "," << v[i] << endl;
		}
		f << "END" << endl;
	}
}

void csv_file_support::lint_vec_write_csv(
		long int *v, int len,
		std::string &fname, std::string &label)
{
	int i;

	{
		ofstream f(fname);

		f << "Case," << label << endl;
		for (i = 0; i < len; i++) {
			f << i << "," << v[i] << endl;
		}
		f << "END" << endl;
	}
}

void csv_file_support::int_vecs_write_csv(
		int *v1, int *v2, int len,
		std::string &fname, std::string &label1, std::string &label2)
{
	int i;

	{
		ofstream f(fname);

		f << "Case," << label1 << "," << label2 << endl;
		for (i = 0; i < len; i++) {
			f << i << "," << v1[i] << "," << v2[i] << endl;
		}
		f << "END" << endl;
	}
}

void csv_file_support::int_vecs3_write_csv(
		int *v1, int *v2, int *v3, int len,
		std::string &fname,
	std::string &label1, std::string &label2, std::string &label3)
{
	int i;

	{
		ofstream f(fname);

		f << "Case," << label1 << "," << label2 << "," << label3 << endl;
		for (i = 0; i < len; i++) {
			f << i << "," << v1[i] << "," << v2[i] << "," << v3[i] << endl;
		}
		f << "END" << endl;
	}
}

void csv_file_support::int_vec_array_write_csv(
		int nb_vecs, int **Vec, int len,
		std::string &fname, std::string *column_label)
{
	int i, j;

	cout << "csv_file_support::int_vec_array_write_csv nb_vecs=" << nb_vecs << endl;
	cout << "column labels:" << endl;
	for (j = 0; j < nb_vecs; j++) {
		cout << j << " : " << column_label[j] << endl;
		}

	{
		ofstream f(fname);

		f << "Row";
		for (j = 0; j < nb_vecs; j++) {
			f << "," << column_label[j];
		}
		f << endl;
		for (i = 0; i < len; i++) {
			f << i;
			for (j = 0; j < nb_vecs; j++) {
				f << "," << Vec[j][i];
			}
			f << endl;
		}
		f << "END" << endl;
	}
}

void csv_file_support::lint_vec_array_write_csv(
		int nb_vecs, long int **Vec, int len,
		std::string &fname, std::string *column_label)
{
	int i, j;

	cout << "csv_file_support::lint_vec_array_write_csv nb_vecs=" << nb_vecs << endl;
	cout << "column labels:" << endl;
	for (j = 0; j < nb_vecs; j++) {
		cout << j << " : " << column_label[j] << endl;
	}

	{
		ofstream f(fname);

		f << "Row";
		for (j = 0; j < nb_vecs; j++) {
			f << "," << column_label[j];
		}
		f << endl;
		for (i = 0; i < len; i++) {
			f << i;
			for (j = 0; j < nb_vecs; j++) {
				f << "," << Vec[j][i];
			}
			f << endl;
		}
		f << "END" << endl;
	}
}

void csv_file_support::int_matrix_write_csv(
		std::string &fname, int *M, int m, int n)
{
	int i, j;

	{
		ofstream f(fname);

		f << "Row";
		for (j = 0; j < n; j++) {
			f << ",C" << j;
		}
		f << endl;
		for (i = 0; i < m; i++) {
			f << i;
			for (j = 0; j < n; j++) {
				f << "," << M[i * n + j];
			}
			f << endl;
		}
		f << "END" << endl;
	}
}

void csv_file_support::lint_matrix_write_csv(
		std::string &fname,
		long int *M, int m, int n)
// outdated, used write_table_of_strings_with_col_headings
// or lint_matrix_write_csv_tabulated instead
{
	int i, j;

	{
		ofstream f(fname);

		f << "Row";
		for (j = 0; j < n; j++) {
			f << ",C" << j;
		}
		f << endl;
		for (i = 0; i < m; i++) {
			f << i;
			for (j = 0; j < n; j++) {
				f << "," << M[i * n + j];
			}
			f << endl;
		}
		f << "END" << endl;
	}
}


void csv_file_support::int_matrix_write_csv_tabulated(
		std::string &fname, std::string &col_heading,
		int *M, int m, int n, int verbose_level)
{

	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::int_matrix_write_csv_tabulated "
				"writing file " << fname << endl;
	}

	int nb_rows = m;
	int nb_cols = 2;


	string *Table;

	Table = new string [nb_rows * nb_cols];


	int i;

	if (false) {
		cout << "csv_file_support::int_matrix_write_csv_tabulated "
				"m = " << m << endl;
		cout << "csv_file_support::int_matrix_write_csv_tabulated "
				"n = " << n << endl;
	}


	for (i = 0; i < nb_rows; i++) {


		Table[i * nb_cols + 0] = std::to_string(i);
		Table[i * nb_cols + 1] = "\"" + Int_vec_stringify(M + i * n, n) + "\"";

		if (false) {
			cout << "csv_file_support::int_matrix_write_csv_tabulated "
					"row i=" << i << " : " << Table[i * nb_cols + 1] << endl;
		}

	}
	miscellaneous::orbiter_kernel_system::file_io Fio;


	std::string *Col_headings;

	Col_headings = new string [nb_cols];

	Col_headings[0] = "row";
	Col_headings[1] = col_heading;


	if (f_v) {
		cout << "csv_file_support::int_matrix_write_csv_tabulated "
				"writing file " << fname << endl;
	}

	Fio.Csv_file_support->write_table_of_strings_with_col_headings(
			fname,
			nb_rows, nb_cols, Table,
			Col_headings,
			verbose_level);

	if (f_v) {
		cout << "csv_file_support::int_matrix_write_csv_tabulated "
				"written file " << fname << " of size "
				<< Fio.file_size(fname) << endl;
	}

	delete [] Table;
	delete [] Col_headings;


	if (f_v) {
		cout << "csv_file_support::int_matrix_write_csv_tabulated "
				"done" << endl;
	}

}



void csv_file_support::lint_matrix_write_csv_tabulated(
		std::string &fname, std::string &col_heading,
		long int *M, int m, int n, int verbose_level)
{

	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::lint_matrix_write_csv_tabulated "
				"writing file " << fname << endl;
	}

	int nb_rows = m;
	int nb_cols = 2;


	string *Table;

	Table = new string [nb_rows * nb_cols];


	int i;

	if (false) {
		cout << "csv_file_support::lint_matrix_write_csv_tabulated "
				"m = " << m << endl;
		cout << "csv_file_support::lint_matrix_write_csv_tabulated "
				"n = " << n << endl;
	}


	for (i = 0; i < nb_rows; i++) {


		Table[i * nb_cols + 0] = std::to_string(i);
		Table[i * nb_cols + 1] = "\"" + Lint_vec_stringify(M + i * n, n) + "\"";

		if (false) {
			cout << "csv_file_support::lint_matrix_write_csv_tabulated "
					"row i=" << i << " : " << Table[i * nb_cols + 1] << endl;
		}

	}
	miscellaneous::orbiter_kernel_system::file_io Fio;


	std::string *Col_headings;

	Col_headings = new string [nb_cols];

	Col_headings[0] = "row";
	Col_headings[1] = col_heading;


	if (f_v) {
		cout << "csv_file_support::lint_matrix_write_csv_tabulated "
				"writing file " << fname << endl;
	}

	Fio.Csv_file_support->write_table_of_strings_with_col_headings(
			fname,
			nb_rows, nb_cols, Table,
			Col_headings,
			verbose_level);

	if (f_v) {
		cout << "csv_file_support::lint_matrix_write_csv_tabulated "
				"written file " << fname << " of size "
				<< Fio.file_size(fname) << endl;
	}

	delete [] Table;
	delete [] Col_headings;


	if (f_v) {
		cout << "csv_file_support::lint_matrix_write_csv_tabulated "
				"done" << endl;
	}

}

void csv_file_support::lint_matrix_write_csv_override_headers(
		std::string &fname,
		std::string *headers, long int *M, int m, int n)
{
	int i, j;

	{
		ofstream f(fname);

		f << "Row";
		for (j = 0; j < n; j++) {
			f << "," << headers[j];
		}
		f << endl;
		for (i = 0; i < m; i++) {
			f << i;
			for (j = 0; j < n; j++) {
				f << "," << M[i * n + j];
			}
			f << endl;
		}
		f << "END" << endl;
	}
}

void csv_file_support::vector_write_csv(
		std::string &fname,
		std::vector<int > &V)
{
	int i, j;
	int m, n;

	m = V.size();
	n = 1;


	{
		ofstream f(fname);

		f << "Row";
		for (j = 0; j < n; j++) {
			f << ",C" << j;
		}
		f << endl;
		for (i = 0; i < m; i++) {
			f << i;
			f << "," << V[i];
			f << endl;
		}
		f << "END" << endl;
	}
}

void csv_file_support::vector_lint_write_csv(
		std::string &fname,
		std::vector<long int > &V)
{
	int i, j;
	int m, n;

	m = V.size();
	n = 1;


	{
		ofstream f(fname);

		f << "Row";
		for (j = 0; j < n; j++) {
			f << ",C" << j;
		}
		f << endl;
		for (i = 0; i < m; i++) {
			f << i;
			f << "," << V[i];
			f << endl;
		}
		f << "END" << endl;
	}
}


void csv_file_support::vector_matrix_write_csv(
		std::string &fname,
		std::vector<std::vector<int> > &V)
{
	int i, j;
	int m, n;

	m = V.size();
	n = V[0].size();
	for (i = 0; i < m; i++) {
		if (V[i].size() != n) {
			cout << "csv_file_support::int_matrix_write_csv "
					"the vectors must have the same length" << endl;
			exit(1);
		}
	}


	{
		ofstream f(fname);

		f << "Row";
		for (j = 0; j < n; j++) {
			f << ",C" << j;
		}
		f << endl;
		for (i = 0; i < m; i++) {
			f << i;
			for (j = 0; j < n; j++) {
				f << "," << V[i][j];
			}
			f << endl;
		}
		f << "END" << endl;
	}
}

void csv_file_support::vector_matrix_write_csv_compact(
		std::string &fname,
		std::vector<std::vector<int> > &V)
{
	int i, j;
	int m, n;

	m = V.size();
	n = V[0].size();
	for (i = 0; i < m; i++) {
		if (V[i].size() != n) {
			cout << "csv_file_support::int_matrix_write_csv "
					"the vectors must have the same length" << endl;
			exit(1);
		}
	}

	int *T;

	T = NEW_int(m * n);
	for (i = 0; i < m; i++) {
		for (j = 0; j < n; j++) {
			T[i * n + j] = V[i][j];
		}
	}


	{
		ofstream f(fname);

		f << "Row,C0" << endl;
		for (i = 0; i < m; i++) {
			f << i;
			string str;

			str = Int_vec_stringify(T + i * n, n);
			f << ",\"" << str << "\"" << endl;
		}
		f << "END" << endl;
	}

	FREE_int(T);
}



void csv_file_support::double_matrix_write_csv(
		std::string &fname, double *M, int m, int n)
{
	int i, j;

	{
		ofstream f(fname);

		f << "Row";
		for (j = 0; j < n; j++) {
			f << ",C" << j;
		}
		f << endl;
		for (i = 0; i < m; i++) {
			f << i;
			for (j = 0; j < n; j++) {
				f << "," << M[i * n + j];
			}
			f << endl;
		}
		f << "END" << endl;
	}
}

void csv_file_support::int_matrix_write_csv_with_labels(
		std::string &fname,
	int *M, int m, int n, const char **column_label)
{
	int i, j;

	{
		ofstream f(fname);

		f << "Row";
		for (j = 0; j < n; j++) {
			f << "," << column_label[j];
		}
		f << endl;
		for (i = 0; i < m; i++) {
			f << i;
			for (j = 0; j < n; j++) {
				f << "," << M[i * n + j];
			}
			f << endl;
		}
		f << "END" << endl;
	}
}

void csv_file_support::lint_matrix_write_csv_with_labels(
		std::string &fname,
	long int *M, int m, int n, const char **column_label)
{
	int i, j;

	{
		ofstream f(fname);

		f << "Row";
		for (j = 0; j < n; j++) {
			f << "," << column_label[j];
		}
		f << endl;
		for (i = 0; i < m; i++) {
			f << i;
			for (j = 0; j < n; j++) {
				f << "," << M[i * n + j];
			}
			f << endl;
		}
		f << "END" << endl;
	}
}

void csv_file_support::int_matrix_read_csv(
		std::string &fname,
	int *&M, int &m, int &n, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i, j;
	long int a;

	if (f_v) {
		cout << "csv_file_support::int_matrix_read_csv "
				"reading file " << fname << endl;
	}
	if (Fio->file_size(fname) <= 0) {
		cout << "csv_file_support::int_matrix_read_csv file " << fname
			<< " does not exist or is empty" << endl;
		cout << "file_size(fname)=" << Fio->file_size(fname) << endl;
		exit(1);
	}
	{
		data_structures::spreadsheet S;

		if (f_v) {
			cout << "csv_file_support::int_matrix_read_csv "
					"before S.read_spreadsheet" << endl;
		}
		S.read_spreadsheet(fname, 0 /* verbose_level - 1*/);
		if (f_v) {
			cout << "csv_file_support::int_matrix_read_csv "
					"after S.read_spreadsheet" << endl;
		}

		m = S.nb_rows - 1;
		n = S.nb_cols - 1;
		if (f_v) {
			cout << "The spreadsheet has " << S.nb_cols << " columns" << endl;
		}
		M = NEW_int(m * n);
		for (i = 0; i < m; i++) {
			for (j = 0; j < n; j++) {

				a = S.get_lint(i + 1, j + 1);
				M[i * n + j] = a;
			}
		}
	}
	if (f_v) {
		cout << "csv_file_support::int_matrix_read_csv done" << endl;
	}
}

void csv_file_support::read_column_as_table_of_int(
		std::string &fname, std::string &col_label,
	int *&M, int &m, int &n, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::read_column_as_table_of_int "
				"reading file " << fname << endl;
	}
	if (Fio->file_size(fname) <= 0) {
		cout << "csv_file_support::read_column_as_table_of_int file " << fname
			<< " does not exist or is empty" << endl;
		cout << "file_size(fname)=" << Fio->file_size(fname) << endl;
		exit(1);
	}

	orbiter_kernel_system::file_io Fio;
	data_structures::set_of_sets *SoS;


	if (f_v) {
		cout << "csv_file_support::read_column_as_table_of_int "
				"reading file " << fname << ", column " << col_label << endl;
	}

	Fio.Csv_file_support->read_column_as_set_of_sets(
			fname, col_label,
				SoS,
				verbose_level);

	if (SoS->nb_sets == 0) {
		cout << "csv_file_support::read_column_as_table_of_int "
				"the file seems to be empty" << endl;
		exit(1);
	}

	m = SoS->nb_sets;
	n = SoS->Set_size[0];
	M = NEW_int(m * n);

	int i;

	for (i = 0; i < m; i++) {
		Lint_vec_copy_to_int(SoS->Sets[i], M + i * n, n);
	}

	FREE_OBJECT(SoS);

	if (f_v) {
		cout << "csv_file_support::read_column_as_table_of_int done" << endl;
	}
}



void csv_file_support::read_column_as_table_of_lint(
		std::string &fname, std::string &col_label,
	long int *&M, int &m, int &n, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::read_column_as_table_of_lint "
				"reading file " << fname << endl;
	}
	if (Fio->file_size(fname) <= 0) {
		cout << "csv_file_support::read_column_as_table_of_lint file " << fname
			<< " does not exist or is empty" << endl;
		cout << "file_size(fname)=" << Fio->file_size(fname) << endl;
		exit(1);
	}

	orbiter_kernel_system::file_io Fio;
	data_structures::set_of_sets *SoS;


	if (f_v) {
		cout << "csv_file_support::read_column_as_table_of_lint "
				"reading file " << fname << ", column " << col_label << endl;
	}

	Fio.Csv_file_support->read_column_as_set_of_sets(
			fname, col_label,
				SoS,
				verbose_level);

	m = SoS->nb_sets;

	if (SoS->nb_sets == 0) {
		cout << "csv_file_support::read_column_as_table_of_lint "
				"the file is empty" << endl;
		//exit(1);
		n = 0;
	}
	else {
		n = SoS->Set_size[0];

	}

	M = NEW_lint(m * n);

	int i;

	for (i = 0; i < m; i++) {
		Lint_vec_copy(SoS->Sets[i], M + i * n, n);
	}

	FREE_OBJECT(SoS);

	if (f_v) {
		cout << "csv_file_support::read_column_as_table_of_lint done" << endl;
	}
}


void csv_file_support::int_matrix_read_csv_no_border(
		std::string &fname,
	int *&M, int &m, int &n, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i, j, a;

	if (f_v) {
		cout << "csv_file_support::int_matrix_read_csv_no_border "
				"reading file " << fname << endl;
	}
	if (Fio->file_size(fname) <= 0) {
		cout << "csv_file_support::int_matrix_read_csv_no_border "
				"file " << fname
			<< " does not exist or is empty" << endl;
		cout << "file_size(fname)=" << Fio->file_size(fname) << endl;
		exit(1);
	}
	{
		data_structures::spreadsheet S;

		if (f_v) {
			cout << "csv_file_support::int_matrix_read_csv_no_border "
					"before S.read_spreadsheet" << endl;
		}
		S.read_spreadsheet(fname, verbose_level - 1);
		if (f_v) {
			cout << "csv_file_support::int_matrix_read_csv_no_border "
					"after S.read_spreadsheet" << endl;
		}

		m = S.nb_rows;
		n = S.nb_cols;
		if (f_v) {
			cout << "The spreadsheet has " << S.nb_cols << " columns" << endl;
		}
		M = NEW_int(m * n);
		for (i = 0; i < m; i++) {
			for (j = 0; j < n; j++) {
				a = S.get_lint(i, j);
				M[i * n + j] = a;
			}
		}
	}
	if (f_v) {
		cout << "csv_file_support::int_matrix_read_csv_no_border done" << endl;
	}
}

void csv_file_support::lint_matrix_read_csv_no_border(
		std::string &fname,
	long int *&M, int &m, int &n, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i, j;

	if (f_v) {
		cout << "csv_file_support::lint_matrix_read_csv_no_border "
				"reading file " << fname << endl;
	}
	if (Fio->file_size(fname) <= 0) {
		cout << "csv_file_support::int_matrix_read_csv_no_border "
				"file " << fname
			<< " does not exist or is empty" << endl;
		cout << "file_size(fname)=" << Fio->file_size(fname) << endl;
		exit(1);
	}
	{
		data_structures::spreadsheet S;

		if (f_v) {
			cout << "csv_file_support::lint_matrix_read_csv_no_border "
					"before S.read_spreadsheet" << endl;
		}
		S.read_spreadsheet(fname, verbose_level - 1);
		if (f_v) {
			cout << "csv_file_support::lint_matrix_read_csv_no_border "
					"after S.read_spreadsheet" << endl;
		}

		m = S.nb_rows;
		n = S.nb_cols;
		if (f_v) {
			cout << "The spreadsheet has "
					<< S.nb_cols << " columns" << endl;
		}
		M = NEW_lint(m * n);

		long int a;

		for (i = 0; i < m; i++) {
			for (j = 0; j < n; j++) {
				a = S.get_lint(i, j);
				M[i * n + j] = a;
			}
		}
	}
	if (f_v) {
		cout << "csv_file_support::lint_matrix_read_csv_no_border done" << endl;
	}
}

void csv_file_support::int_matrix_read_csv_data_column(
		std::string &fname,
	int *&M, int &m, int &n, int col_idx, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i, j, a;

	if (f_v) {
		cout << "csv_file_support::int_matrix_read_csv_data_column "
				"reading file " << fname << " column=" << col_idx << endl;
	}
	if (Fio->file_size(fname) <= 0) {
		cout << "csv_file_support::int_matrix_read_csv_data_column "
				"file " << fname
			<< " does not exist or is empty" << endl;
		cout << "file_size(fname)=" << Fio->file_size(fname) << endl;
		exit(1);
	}
	{
		data_structures::spreadsheet S;

		if (f_v) {
			cout << "csv_file_support::int_matrix_read_csv_data_column "
					"before S.read_spreadsheet" << endl;
		}
		S.read_spreadsheet(fname, verbose_level - 1);
		if (f_v) {
			cout << "csv_file_support::int_matrix_read_csv_data_column "
					"after S.read_spreadsheet" << endl;
		}
		{
			int *v;
			int sz;
			string str, str2;
			data_structures::string_tools ST;

			S.get_string(str, 1, col_idx);

			cout << "csv_file_support::int_matrix_read_csv_data_column "
					"read " << str << endl;

			ST.drop_quotes(str, str2);
			Int_vec_scan(str2, v, sz);

			FREE_int(v);
			n = sz;
		}
		m = S.nb_rows - 1;
		if (f_v) {
			cout << "The spreadsheet has " << m << " rows" << endl;
			cout << "The spreadsheet has " << S.nb_cols << " columns" << endl;
		}
		M = NEW_int(m * n);
		for (i = 0; i < m; i++) {
			string str, str2;
			int *v;
			int sz;
			data_structures::string_tools ST;

			S.get_string(str, i + 1, col_idx);
			cout << "csv_file_support::int_matrix_read_csv_data_column "
					"row " << i << " read " << str << endl;
			ST.drop_quotes(str, str2);
			Int_vec_scan(str2, v, sz);

			if (sz != n) {
				cout << "sz != n" << endl;
				cout << "sz=" << sz << endl;
				cout << "n=" << n << endl;
				exit(1);
			}
			for (j = 0; j < sz; j++) {
				a = v[j];
				M[i * n + j] = a;
			}
			FREE_int(v);
		}
	}
	if (f_v) {
		cout << "csv_file_support::int_matrix_read_csv_data_column done" << endl;
	}
}


void csv_file_support::lint_matrix_read_csv_data_column(
		std::string &fname,
	long int *&M, int &m, int &n, int col_idx, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i, j;

	if (f_v) {
		cout << "csv_file_support::lint_matrix_read_csv_data_column "
				"reading file " << fname << " column=" << col_idx << endl;
	}
	if (Fio->file_size(fname) <= 0) {
		cout << "csv_file_support::lint_matrix_read_csv_data_column "
				"file " << fname
			<< " does not exist or is empty" << endl;
		cout << "file_size(fname)=" << Fio->file_size(fname) << endl;
		exit(1);
	}
	{
		data_structures::spreadsheet S;

		if (f_v) {
			cout << "csv_file_support::lint_matrix_read_csv_data_column "
					"before S.read_spreadsheet" << endl;
		}
		S.read_spreadsheet(fname, verbose_level - 1);
		if (f_v) {
			cout << "csv_file_support::lint_matrix_read_csv_data_column "
					"after S.read_spreadsheet" << endl;
		}
		{
			long int *v;
			int sz;
			string str, str2;
			data_structures::string_tools ST;

			S.get_string(str, 1, col_idx);

			cout << "csv_file_support::lint_matrix_read_csv_data_column "
					"read " << str << endl;

			ST.drop_quotes(str, str2);
			Lint_vec_scan(str2, v, sz);

			FREE_lint(v);
			n = sz;
		}
		m = S.nb_rows - 1;
		if (f_v) {
			cout << "csv_file_support::lint_matrix_read_csv_data_column "
					"The spreadsheet has " << m << " rows" << endl;
			cout << "csv_file_support::lint_matrix_read_csv_data_column "
					"The spreadsheet has " << S.nb_cols << " columns" << endl;
		}
		M = NEW_lint(m * n);
		for (i = 0; i < m; i++) {
			string str, str2;
			long int *v;
			int sz;
			data_structures::string_tools ST;

			S.get_string(str, i + 1, col_idx);
			cout << "csv_file_support::lint_matrix_read_csv_data_column "
					"row " << i << " read " << str << endl;
			ST.drop_quotes(str, str2);
			Lint_vec_scan(str2, v, sz);

			long int a;
			if (sz != n) {
				cout << "sz != n" << endl;
				cout << "sz=" << sz << endl;
				cout << "n=" << n << endl;
				exit(1);
			}
			for (j = 0; j < sz; j++) {
				a = v[j];
				M[i * n + j] = a;
			}
			FREE_lint(v);
		}
	}
	if (f_v) {
		cout << "csv_file_support::lint_matrix_read_csv_data_column done" << endl;
	}
}

void csv_file_support::lint_matrix_read_csv_data_column_by_label(
		std::string &fname,
	long int *&M, int &m, int &n, std::string &col_label, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i, j;

	if (f_v) {
		cout << "csv_file_support::lint_matrix_read_csv_data_column_by_label "
				"reading file " << fname << " column=" << col_label << endl;
	}
	if (Fio->file_size(fname) <= 0) {
		cout << "csv_file_support::lint_matrix_read_csv_data_column_by_label "
				"file " << fname
			<< " does not exist or is empty" << endl;
		cout << "file_size(fname)=" << Fio->file_size(fname) << endl;
		exit(1);
	}
	{
		data_structures::spreadsheet S;

		if (f_v) {
			cout << "csv_file_support::lint_matrix_read_csv_data_column_by_label "
					"before S.read_spreadsheet" << endl;
		}
		S.read_spreadsheet(fname, verbose_level - 1);
		if (f_v) {
			cout << "csv_file_support::lint_matrix_read_csv_data_column_by_label "
					"after S.read_spreadsheet" << endl;
		}

		int col_idx;

		col_idx = S.find_column(col_label);
		if (f_v) {
			cout << "csv_file_support::lint_matrix_read_csv_data_column_by_label "
					"found label " << col_label << " to be column " << col_idx << endl;
		}


		{
			long int *v;
			int sz;
			string str, str2;
			data_structures::string_tools ST;

			S.get_string(str, 1, col_idx);

			cout << "csv_file_support::lint_matrix_read_csv_data_column_by_label "
					"read " << str << endl;

			ST.drop_quotes(str, str2);
			Lint_vec_scan(str2, v, sz);

			FREE_lint(v);
			n = sz;
		}
		m = S.nb_rows - 1;
		if (f_v) {
			cout << "csv_file_support::lint_matrix_read_csv_data_column_by_label "
					"The spreadsheet has " << m << " rows" << endl;
			cout << "csv_file_support::lint_matrix_read_csv_data_column_by_label "
					"The spreadsheet has " << S.nb_cols << " columns" << endl;
		}
		M = NEW_lint(m * n);
		for (i = 0; i < m; i++) {
			string str, str2;
			long int *v;
			int sz;
			data_structures::string_tools ST;

			S.get_string(str, i + 1, col_idx);
			cout << "csv_file_support::lint_matrix_read_csv_data_column_by_label "
					"row " << i << " read " << str << endl;
			ST.drop_quotes(str, str2);
			Lint_vec_scan(str2, v, sz);

			long int a;
			if (sz != n) {
				cout << "sz != n" << endl;
				cout << "sz=" << sz << endl;
				cout << "n=" << n << endl;
				exit(1);
			}
			for (j = 0; j < sz; j++) {
				a = v[j];
				M[i * n + j] = a;
			}
			FREE_lint(v);
		}
	}
	if (f_v) {
		cout << "csv_file_support::lint_matrix_read_csv_data_column_by_label done" << endl;
	}
}





void csv_file_support::lint_matrix_read_csv(
		std::string &fname,
	long int *&M, int &m, int &n, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i, j;
	long int a;

	if (f_v) {
		cout << "csv_file_support::lint_matrix_read_csv "
				"reading file " << fname << endl;
	}
	if (Fio->file_size(fname) <= 0) {
		cout << "csv_file_support::lint_matrix_read_csv file " << fname
			<< " does not exist or is empty" << endl;
		cout << "file_size(fname)=" << Fio->file_size(fname) << endl;
		exit(1);
	}
	{
		data_structures::spreadsheet S;

		S.read_spreadsheet(fname, verbose_level - 1);

		m = S.nb_rows - 1;
		n = S.nb_cols - 1;
		M = NEW_lint(m * n);
		for (i = 0; i < m; i++) {
			for (j = 0; j < n; j++) {
				a = S.get_lint(i + 1, j + 1);
				M[i * n + j] = a;
			}
		}
	}
	if (f_v) {
		cout << "csv_file_support::lint_matrix_read_csv done" << endl;
	}

}


miscellaneous::data_structures::lint_matrix *csv_file_support::read_lint_matrix_csv(
		std::string &fname,
	int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i, j;
	long int a;

	if (f_v) {
		cout << "csv_file_support::read_lint_matrix_csv "
				"reading file " << fname << endl;
	}
	if (Fio->file_size(fname) <= 0) {
		cout << "csv_file_support::read_lint_matrix_csv file " << fname
			<< " does not exist or is empty" << endl;
		cout << "file_size(fname)=" << Fio->file_size(fname) << endl;
		exit(1);
	}

	miscellaneous::data_structures::lint_matrix *M;

	M = NEW_OBJECT(miscellaneous::data_structures::lint_matrix);

	//long int *M;
	int m, n;

	{
		data_structures::spreadsheet S;

		S.read_spreadsheet(fname, verbose_level - 1);

		m = S.nb_rows - 1;
		n = S.nb_cols - 1;

		M->allocate(m, n);
		//M = NEW_lint(m * n);
		for (i = 0; i < m; i++) {
			for (j = 0; j < n; j++) {
				a = S.get_lint(i + 1, j + 1);
				M->s_ij(i, j) = a;
			}
		}
	}

	if (f_v) {
		cout << "csv_file_support::read_lint_matrix_csv done" << endl;
	}
	return M;

}


void csv_file_support::double_matrix_read_csv(
		std::string &fname,
	double *&M, int &m, int &n, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i, j;

	if (f_v) {
		cout << "csv_file_support::double_matrix_read_csv reading file "
			<< fname << endl;
	}
	if (Fio->file_size(fname) <= 0) {
		cout << "csv_file_support::double_matrix_read_csv file " << fname
			<< " does not exist or is empty" << endl;
		cout << "file_size(fname)=" << Fio->file_size(fname) << endl;
		exit(1);
	}
	{
		data_structures::spreadsheet S;
		double d;

		S.read_spreadsheet(fname, 0/*verbose_level - 1*/);

		m = S.nb_rows - 1;
		n = S.nb_cols - 1;
		M = new double [m * n];
		for (i = 0; i < m; i++) {
			for (j = 0; j < n; j++) {
				d = S.get_double(i + 1, j + 1);
				M[i * n + j] = d;
			}
		}
	}
	if (f_v) {
		cout << "csv_file_support::double_matrix_read_csv done" << endl;
	}
}


void csv_file_support::do_csv_file_select_rows(
		std::string &fname,
		std::string &rows_text,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::do_csv_file_select_rows" << endl;
	}

	do_csv_file_select_rows_worker(fname, rows_text, false, verbose_level);

	if (f_v) {
		cout << "csv_file_support::do_csv_file_select_rows done" << endl;
	}
}

void csv_file_support::do_csv_file_select_rows_by_file(
		std::string &fname,
		std::string &rows_fname,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::do_csv_file_select_rows_by_file" << endl;
	}

	int *M;
	int m, n;

	Fio->Csv_file_support->int_matrix_read_csv(
			rows_fname,
			M, m, n, verbose_level);

	int *select;
	int nb_select;
	int i;

	nb_select = m;
	select = NEW_int(nb_select);
	for (i = 0; i < nb_select; i++) {
		select[i] = M[i * n + 1];
	}


	data_structures::string_tools ST;
	string fname_out;

	fname_out = fname;
	ST.chop_off_extension(fname_out);
	fname_out += "_transversal.csv";


	data_structures::spreadsheet S;

	S.read_spreadsheet(fname, verbose_level);
	int nb_rows_in_file;

	nb_rows_in_file = S.nb_rows - 1;

	if (f_v) {
		cout << "csv_file_support::do_csv_file_select_rows_by_file "
				"nb_rows_in_file = " << nb_rows_in_file << endl;
	}


	{
		ofstream ost(fname_out);
		//ost << "Row,";
		S.print_table_row(0, false, ost);
		for (i = 0; i < nb_select; i++) {
			//ost << i << ",";
			S.print_table_row(select[i] + 1, false, ost);
		}
		ost << "END" << endl;
	}
	cout << "Written file " << fname_out
			<< " of size " << Fio->file_size(fname_out) << endl;

	//do_csv_file_select_rows_worker(fname, rows_text, false, verbose_level);

	if (f_v) {
		cout << "csv_file_support::do_csv_file_select_rows_by_file done" << endl;
	}
}

void csv_file_support::do_csv_file_select_rows_complement(
		std::string &fname,
		std::string &rows_text,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::do_csv_file_select_rows" << endl;
	}

	do_csv_file_select_rows_worker(fname, rows_text, true, verbose_level);

	if (f_v) {
		cout << "csv_file_support::do_csv_file_select_rows done" << endl;
	}
}

void csv_file_support::do_csv_file_select_rows_worker(
		std::string &fname,
		std::string &rows_text,
		int f_complement,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::do_csv_file_select_rows_worker" << endl;
	}

	data_structures::spreadsheet S;

	S.read_spreadsheet(fname, verbose_level);
	int nb_rows_in_file;

	nb_rows_in_file = S.nb_rows - 1;

	if (f_v) {
		cout << "csv_file_support::do_csv_file_select_rows_worker "
				"nb_rows_in_file = " << nb_rows_in_file << endl;
	}


	int *Rows0;
	int nb_rows0;
	int *Rows;
	int nb_rows;
	data_structures::string_tools ST;

	Int_vec_scan(rows_text, Rows0, nb_rows0);

	Rows = NEW_int(nb_rows_in_file);

	if (f_complement) {
		Int_vec_complement_to(Rows0, Rows, nb_rows_in_file, nb_rows0);
		nb_rows = nb_rows_in_file - nb_rows0;
	}
	else {
		Int_vec_copy(Rows0, Rows, nb_rows0);
		nb_rows = nb_rows0;
	}

	if (f_v) {
		cout << "csv_file_support::do_csv_file_select_rows_worker "
				"restricting to the rows:" << endl;
		Int_vec_print(cout, Rows, nb_rows);
		cout << endl;
	}

	//int i;


#if 1
	string fname_out;

	fname_out = fname;
	ST.chop_off_extension(fname_out);
	fname_out += "_select.csv";

	int f_add_local_counter = true;

	S.print_table_with_row_subset(
			Rows, nb_rows, fname_out, f_add_local_counter, verbose_level);

#if 0
	{
		ofstream ost(fname_out);
		//ost << "Row,";
		S.print_table_row(0, false, ost);
		for (i = 0; i < nb_rows; i++) {
			//ost << i << ",";
			S.print_table_row(Rows[i] + 1, false, ost);
		}
		ost << "END" << endl;
	}
#endif

	//cout << "Written file " << fname_out
	//		<< " of size " << Fio->file_size(fname_out) << endl;
#endif

	FREE_int(Rows0);
	FREE_int(Rows);

	if (f_v) {
		cout << "csv_file_support::do_csv_file_select_rows_worker done" << endl;
	}
}



void csv_file_support::do_csv_file_split_rows_modulo(
		std::string &fname,
		int split_modulo,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::do_csv_file_split_rows_modulo" << endl;
	}
	data_structures::string_tools ST;
	data_structures::spreadsheet S;

	S.read_spreadsheet(fname, verbose_level);


	int i, I;

	for (I = 0; I < split_modulo; I++) {

		string fname_out;

		fname_out = fname;
		ST.chop_off_extension(fname_out);
		fname_out += "_split_" + std::to_string(I)
				+ "_mod_" + std::to_string(split_modulo) + ".csv";

		{
			ofstream ost(fname_out);
			S.print_table_row(0, false, ost);
			for (i = 0; i < S.nb_rows - 1; i++) {
				if ((i % split_modulo) != I) {
					continue;
				}
				//ost << i << ",";
				S.print_table_row(i + 1, false, ost);
				}
			ost << "END" << endl;
		}
		cout << "Written file " << fname_out
				<< " of size " << Fio->file_size(fname_out) << endl;
	}

	if (f_v) {
		cout << "csv_file_support::do_csv_file_split_rows_modulo done" << endl;
	}
}

void csv_file_support::do_csv_file_select_cols(
		std::string &fname,
		std::string &fname_append,
		std::string &cols_text,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::do_csv_file_select_cols" << endl;
	}
	if (f_v) {
		cout << "csv_file_support::do_csv_file_select_cols "
				"fname = " << fname << endl;
		cout << "csv_file_support::do_csv_file_select_cols "
				"fname_append = " << fname_append << endl;
		cout << "csv_file_support::do_csv_file_select_cols "
				"cols_text = " << cols_text << endl;
	}

	//Int_vec_scan(cols_text, Cols, nb_cols);

	miscellaneous::data_structures::string_tools String;

	std::vector<std::string> headings_in;


	String.parse_comma_separated_list(
			cols_text,
			headings_in,
			verbose_level);


#if 0
	data_structures::vector_builder *vb;

	vb = Get_vector(cols_text);

	nb_cols = vb->len;
	Cols = vb->v;
#endif
	//long int *v;
	//int len;


	data_structures::spreadsheet S;

	S.read_spreadsheet(fname, verbose_level);


	int nb_rows;

	nb_rows = S.nb_rows;
	if (f_v) {
		cout << "csv_file_support::do_csv_file_select_cols "
				"nb_rows=" << nb_rows << endl;
		cout << "csv_file_support::do_csv_file_select_cols "
				"cols_text=" << cols_text << endl;
	}

	long int *Cols;
	int nb_cols;
	int j;

	nb_cols = headings_in.size();

	Cols = NEW_lint(nb_cols);

	for (j = 0; j < nb_cols; j++) {
		if (f_v) {
			cout << "csv_file_support::do_csv_file_select_cols "
					"searching for column " << headings_in[j] << endl;
		}
		Cols[j] = S.find_column(headings_in[j]);
	}

	if (f_v) {
		cout << "csv_file_support::do_csv_file_select_cols "
				"Cols=";
		Lint_vec_print(cout, Cols, nb_cols);
		cout << endl;
	}

	std::string *Header_rows;
	std::string *Header_cols;
	std::string *T;
	int nb_r, nb_c;

	S.stringify_but_keep_first_column(
			Header_rows, Header_cols, T,
			nb_r, nb_c,
			verbose_level - 1);

	int i;

	if (false) {
		cout << "Header_cols" << endl;
		for (j = 0; j < nb_c; j++) {
			cout << j << " : " << Header_cols[j] << endl;
		}
		cout << "Header_rows" << endl;
		for (i = 0; i < nb_r; i++) {
			cout << i << " : " << Header_rows[i] << endl;
		}
		cout << "T" << endl;
		for (i = 0; i < nb_r; i++) {
			for (j = 0; j < nb_c; j++) {
				cout << i << "," << j << " : " << T[i * nb_c + j] << endl;

			}
		}
	}

	std::string *Header_cols2;
	std::string *T2;

	Header_cols2 = new string [nb_cols];
	for (j = 0; j < nb_cols; j++) {
		Header_cols2[j] = Header_cols[Cols[j]];
	}

	if (f_v) {
		cout << "csv_file_support::do_csv_file_select_cols "
				"Columns" << endl;
		for (j = 0; j < nb_cols; j++) {
			cout << j << " : " << headings_in[j] << " : " << Cols[j] << " : " << Header_cols2[j] << endl;
		}
	}


	T2 = new string [nb_r * nb_cols];
	for (i = 0; i < nb_r; i++) {
		for (j = 0; j < nb_cols; j++) {
			T2[i * nb_cols + j] = "\"" + T[i * nb_c + Cols[j]] + "\"";

		}
	}


	data_structures::string_tools ST;
	string fname_out;

	fname_out = fname;
	ST.chop_off_extension(fname_out);
	fname_out += fname_append;
	fname_out += ".csv";


	string headings;


	for (j = 0; j < nb_cols; j++) {
		headings += Header_cols2[j];
		if (j < nb_cols - 1) {
			headings += ",";
		}
	}

	if (f_v) {
		cout << "csv_file_support::do_csv_file_select_cols "
				"before Fio.Csv_file_support->write_table_of_strings" << endl;
	}
	Fio->Csv_file_support->write_table_of_strings(
			fname_out,
			nb_r, nb_cols, T2,
			headings,
			verbose_level);

	if (f_v) {
		cout << "conjugacy_classes_and_normalizers::export_csv "
				"after Fio.Csv_file_support->write_table_of_strings" << endl;
	}




	cout << "Written file " << fname_out
			<< " of size " << Fio->file_size(fname_out) << endl;


	FREE_lint(Cols);

	if (f_v) {
		cout << "csv_file_support::do_csv_file_select_cols done" << endl;
	}
}



void csv_file_support::do_csv_file_select_cols_by_label(
		std::string &fname,
		std::string &fname_append,
		std::string &cols_label,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::do_csv_file_select_cols_by_label" << endl;
	}
	if (f_v) {
		cout << "csv_file_support::do_csv_file_select_cols_by_label "
				"fname = " << fname << endl;
		cout << "csv_file_support::do_csv_file_select_cols_by_label "
				"fname_append = " << fname_append << endl;
		cout << "csv_file_support::do_csv_file_select_cols_by_label "
				"cols_label = " << cols_label << endl;
	}


	data_structures::string_tools String;
	std::vector<std::string> Headings;

	String.parse_comma_separated_list(
			cols_label, Headings,
			verbose_level);
	if (f_v) {
		int j;
		cout << "Headings" << endl;
		for (j = 0; j < Headings.size(); j++) {
			cout << j << " : " << Headings[j] << endl;
		}
	}


	data_structures::spreadsheet S;

	S.read_spreadsheet(fname, verbose_level);


	int nb_rows;

	nb_rows = S.nb_rows;
	if (f_v) {
		cout << "csv_file_support::do_csv_file_select_cols_by_label "
				"nb_rows=" << nb_rows << endl;
	}




	std::string *Header_rows;
	std::string *Header_cols;
	std::string *T;
	int nb_r, nb_c;

	S.stringify(
			Header_rows, Header_cols, T,
			nb_r, nb_c,
			verbose_level - 1);

	int i, j;

	if (false) {
		cout << "Header_cols" << endl;
		for (j = 0; j < nb_c; j++) {
			cout << j << " : " << Header_cols[j] << endl;
		}
		cout << "Header_rows" << endl;
		for (i = 0; i < nb_r; i++) {
			cout << i << " : " << Header_rows[i] << endl;
		}
		cout << "T" << endl;
		for (i = 0; i < nb_r; i++) {
			for (j = 0; j < nb_c; j++) {
				cout << i << "," << j << " : " << T[i * nb_c + j] << endl;

			}
		}
	}

	std::string *T2;
	int nb_selected_cols;
	int *Col_idx;

	nb_selected_cols = Headings.size();

	Col_idx = NEW_int(nb_selected_cols);
	for (i = 0; i < nb_selected_cols; i++) {
		Col_idx[i] = -1;
		for (j = 0; j < nb_c; j++) {
			if (String.compare_string_string(Header_cols[j], Headings[i]) == 0) {
				Col_idx[i] = j;
				break;
			}
		}
		if (Col_idx[i] == -1) {
			cout << "Cannot find column with label " << Headings[i] << endl;
			exit(1);
		}
	}



	T2 = new string [nb_r * nb_selected_cols];
	for (i = 0; i < nb_r; i++) {
		for (j = 0; j < nb_selected_cols; j++) {
			T2[i * nb_selected_cols + j] = T[i * nb_c + Col_idx[j]];

		}
	}


	data_structures::string_tools ST;
	string fname_out;

	fname_out = fname_append;
	//fname_out += ".csv";


	string headings;


	for (j = 0; j < nb_selected_cols; j++) {
		headings += Headings[j];
		if (j < nb_selected_cols - 1) {
			headings += ",";
		}
	}

	if (f_v) {
		cout << "csv_file_support::do_csv_file_select_cols_by_label "
				"before Fio.Csv_file_support->write_table_of_strings" << endl;
	}
	Fio->Csv_file_support->write_table_of_strings(
			fname_out,
			nb_r, nb_selected_cols, T2,
			headings,
			verbose_level);

	if (f_v) {
		cout << "csv_file_support::do_csv_file_select_cols_by_label "
				"after Fio.Csv_file_support->write_table_of_strings" << endl;
	}




	cout << "Written file " << fname_out
			<< " of size " << Fio->file_size(fname_out) << endl;

	delete [] T;
	delete [] T2;

	FREE_int(Col_idx);
	if (f_v) {
		cout << "csv_file_support::do_csv_file_select_cols_by_label done" << endl;
	}
}




void csv_file_support::do_csv_file_select_rows_and_cols(
		std::string &fname,
		std::string &rows_text, std::string &cols_text,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::do_csv_file_select_rows_and_cols" << endl;
	}
	int *Rows;
	int nb_rows;
	int *Cols;
	int nb_cols;
	data_structures::string_tools ST;

	Int_vec_scan(rows_text, Rows, nb_rows);
	cout << "Rows: ";
	Int_vec_print(cout, Rows, nb_rows);
	cout << endl;

	Int_vec_scan(cols_text, Cols, nb_cols);
	cout << "Cols: ";
	Int_vec_print(cout, Cols, nb_cols);
	cout << endl;

	data_structures::spreadsheet S;

	S.read_spreadsheet(fname, verbose_level);


	int i;



	string fname_out;

	fname_out = fname;
	ST.chop_off_extension(fname_out);
	fname_out += "_select.csv";

	{
		ofstream ost(fname_out);




		ost << "Row,";
		S.print_table_row_with_column_selection(
				0, false, Cols, nb_cols, ost, verbose_level);

		for (i = 0; i < nb_rows; i++) {


			S.print_table_row(Rows[i] + 1, false, cout);
			cout << endl;

			ost << i << ",";
			S.print_table_row_with_column_selection(Rows[i] + 1, false,
					Cols, nb_cols, ost, verbose_level);
			}
		ost << "END" << endl;
	}
	cout << "Written file " << fname_out
			<< " of size " << Fio->file_size(fname_out) << endl;


	FREE_int(Rows);
	FREE_int(Cols);
	if (f_v) {
		cout << "csv_file_support::do_csv_file_select_rows done" << endl;
	}
}

void csv_file_support::do_csv_file_extract_column_to_txt(
		std::string &csv_fname, std::string &col_label,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::do_csv_file_extract_column_to_txt" << endl;
	}
	string fname;
	data_structures::string_tools ST;

	data_structures::spreadsheet *S;
	int identifier_column;

	S = NEW_OBJECT(data_structures::spreadsheet);

	S->read_spreadsheet(csv_fname, 0 /*verbose_level*/);
	cout << "Table " << csv_fname << " has been read" << endl;


	identifier_column = S->find_column(col_label);


	fname = csv_fname;
	ST.replace_extension_with(fname, "_");
	fname += col_label + ".txt";




	{
		ofstream ost(fname);

		int i, j;

		for (i = 1; i < S->nb_rows; i++) {
			string entry;
			long int *v;
			int sz;

			S->get_string(entry, i, identifier_column);
			Lint_vec_scan(entry, v, sz);
			ost << sz;
			for (j = 0; j < sz; j++) {
				ost << " " << v[j];
			}
			ost << endl;
			FREE_lint(v);
		}
		ost << -1 << endl;
	}
	if (f_v) {
		cout << "Written file " << fname
				<< " of size " << Fio->file_size(fname) << endl;
	}

	if (f_v) {
		cout << "csv_file_support::do_csv_file_extract_column_to_txt done" << endl;
	}
}



void csv_file_support::do_csv_file_filter(
		std::string &csv_fname,
		std::string &col_label, std::string &filter_value,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::do_csv_file_filter" << endl;
		cout << "csv_file_support::do_csv_file_filter col_label=" << col_label << endl;
		cout << "csv_file_support::do_csv_file_filter filter_value=" << filter_value << endl;
	}
	string fname;
	data_structures::string_tools ST;

	data_structures::spreadsheet *S;
	int identifier_column;

	S = NEW_OBJECT(data_structures::spreadsheet);

	if (f_v) {
		cout << "csv_file_support::do_csv_file_filter before S->read_spreadsheet" << endl;
		cout << "csv_file_support::do_csv_file_filter csv_fname = " << csv_fname << endl;
	}
	S->read_spreadsheet(csv_fname, verbose_level - 2);
	if (f_v) {
		cout << "csv_file_support::do_csv_file_filter after S->read_spreadsheet" << endl;
	}
	cout << "Table " << csv_fname << " has been read" << endl;


	identifier_column = S->find_column(col_label);


	fname = csv_fname;
	ST.replace_extension_with(fname, "_");
	fname += "f_" + col_label + "_" + filter_value + ".csv";




	{
		ofstream ost(fname);

		int i, j;


		ost << "ROW,ISO,ROWORIG,";

		S->print_table_row(0, false, ost);


		j = 0;
		for (i = 0; i < S->nb_rows - 1; i++) {
			string entry;

			S->get_string(entry, i + 1, identifier_column);

			if (entry == filter_value) {
				ost << j << ",";
				ost << j << ",";
				ost << i << ",";
				S->print_table_row(i + 1, false, ost);
				j++;
			}
		}
		ost << "END" << endl;
	}
	if (f_v) {
		cout << "Written file " << fname
				<< " of size " << Fio->file_size(fname) << endl;
	}

	if (f_v) {
		cout << "csv_file_support::do_csv_file_filter done" << endl;
	}
}



void csv_file_support::do_csv_file_sort_each_row(
		std::string &csv_fname, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::do_csv_file_sort_each_row" << endl;
	}
	int *M;
	int m, n;
	data_structures::sorting Sorting;
	int i;
	string fname;
	data_structures::string_tools ST;

	int_matrix_read_csv(csv_fname, M, m, n, verbose_level);
	for (i = 0; i < m; i++) {
		Sorting.int_vec_heapsort(M + i * n, n);
	}
	fname = csv_fname;
	ST.replace_extension_with(fname, "_sorted.csv");

	int_matrix_write_csv(fname, M, m, n);

	if (f_v) {
		cout << "Written file " << fname << " of size " << Fio->file_size(fname) << endl;
	}

	if (f_v) {
		cout << "csv_file_support::do_csv_file_sort_each_row done" << endl;
	}
}

void csv_file_support::do_csv_file_join(
		std::vector<std::string> &csv_file_join_fname,
		std::vector<std::string> &csv_file_join_identifier,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::do_csv_file_join" << endl;
	}

	int nb_files;
	int i;

	nb_files = csv_file_join_fname.size();

	data_structures::spreadsheet *S;
	int *identifier_column;

	S = new data_structures::spreadsheet[nb_files];
	identifier_column = NEW_int(nb_files);

	for (i = 0; i < nb_files; i++) {
		cout << "Reading table " << csv_file_join_fname[i] << endl;
		S[i].read_spreadsheet(csv_file_join_fname[i], 0 /*verbose_level*/);
		cout << "Table " << csv_file_join_fname[i] << " has been read" << endl;
#if 0
		if (i == 0) {
			cout << "The first table is:" << endl;
			S[0].print_table(cout, false);
		}
#endif
		if (false) {
			cout << "The " << i << "th table is:" << endl;
			S[i].print_table(cout, false);
		}


	}

#if 0
	cout << "adding " << nb_with << " -with entries" << endl;
	for (i = 0; i < nb_with; i++) {
		S[with_table[i]].add_column_with_constant_value(with_label[i], with_value[i]);
		}
#endif

	for (i = 0; i < nb_files; i++) {
		identifier_column[i] = S[i].find_column(csv_file_join_identifier[i]);
		cout << "Table " << csv_file_join_fname[i]
			<< ", identifier " << identifier_column[i] << endl;
	}

#if 0
	for (i = 0; i < nb_files; i++) {
		by_column[i] = S[i].find_by_column(join_by);
		cout << "File " << fname[i] << " by_column[" << i << "]=" << by_column[i] << endl;
	}
#endif

	cout << "joining " << nb_files << " files" << endl;
	for (i = 1; i < nb_files; i++) {
		cout << "Joining table " << 0 << " = " << csv_file_join_fname[0]
			<< " with table " << i << " = " << csv_file_join_fname[i] << endl;
		S[0].join_with(
				S + i,
				identifier_column[0], identifier_column[i],
				verbose_level - 2);
		cout << "joining " << csv_file_join_fname[0]
			<< " with table " << csv_file_join_fname[i] << " done" << endl;
#if 0
		cout << "After join, the table is:" << endl;
		S[0].print_table(cout, false);
#endif
	}






#if 0
	if (f_drop) {
		S[0].remove_rows(drop_column, drop_label, verbose_level);
	}
#endif


	string save_fname;
	data_structures::string_tools ST;

	save_fname = csv_file_join_fname[0];
	ST.chop_off_extension(save_fname);
	save_fname += "_joined.csv";

	{
		ofstream f(save_fname);
		S[0].print_table(f, false);
		f << "END" << endl;
	}
	cout << "Written file " << save_fname
			<< " of size " << Fio->file_size(save_fname) << endl;


	if (f_v) {
		cout << "csv_file_support::do_csv_file_join done" << endl;
	}
}

void csv_file_support::do_csv_file_concatenate(
		std::vector<std::string> &fname_in, std::string &fname_out,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::do_csv_file_concatenate" << endl;
	}

	int nb_files;
	int i;

	nb_files = fname_in.size();

	data_structures::spreadsheet *S;
	//int *identifier_column;

	S = new data_structures::spreadsheet[nb_files];
	//identifier_column = NEW_int(nb_files);

	std::string *Header_cols;
	std::string **T;
	int *Nb_r;
	int *Nb_c;
	int nb_r = 0;
	int nb_c = 0;

	Nb_r = NEW_int(nb_files);
	Nb_c = NEW_int(nb_files);
	T = (std::string **) NEW_pvoid(nb_files);

	for (i = 0; i < nb_files; i++) {
		cout << "Reading table " << fname_in[i] << endl;
		S[i].read_spreadsheet(fname_in[i], 0 /*verbose_level*/);
		cout << "Table " << fname_in[i] << " has been read" << endl;

		if (false) {
			cout << "The " << i << "-th table is:" << endl;
			S[i].print_table(cout, false);
		}

		std::string *Header_rows1;
		std::string *Header_cols1;
		std::string *T1;

		S[i].stringify(
				Header_rows1, Header_cols1, T1,
				Nb_r[i], Nb_c[i],
				verbose_level);

		if (i == 0) {
			Header_cols = Header_cols1;
			nb_c = Nb_c[0];
		}
		else {
			delete [] Header_cols1;

			if (Nb_c[i] != Nb_c[0]) {
				cout << "The number of columns is not constant, cannot merge" << endl;
				cout << "problem in file " << fname_in[0] << " with " << Nb_c[0] << " columns" << endl;
				cout << "problem in file " << fname_in[i] << " with " << Nb_c[i] << " columns" << endl;
				exit(1);
			}
		}

		delete [] Header_rows1;

		T[i] = T1;
		nb_r += Nb_r[i];

	}

	std::string *Table;
	int r, j, h;


	Table = new std::string [nb_r * nb_c];
	r = 0;
	for (h = 0; h < nb_files; h++) {
		for (i = 0; i < Nb_r[h]; i++, r++) {
			for (j = 0; j < nb_c; j++) {
				Table[r * nb_c + j] = T[h][i * nb_c + j];
			}
		}
	}

	write_table_of_strings_with_col_headings(
			fname_out,
			nb_r, nb_c, Table,
			Header_cols,
			verbose_level);

#if 0
	{
		ofstream ost(fname_out);
		int j;
		int f_enclose_in_parentheses = false;

		S[0].print_table_row(
				0, f_enclose_in_parentheses, ost);
		for (i = 0; i < nb_files; i++) {
			//S[i].print_table(ost, false);
			for (j = 1; j < S[i].nb_rows; j++) {
				S[i].print_table_row(
						j, f_enclose_in_parentheses, ost);
			}
		}
		ost << "END" << endl;
	}
#endif
	cout << "Written file " << fname_out
			<< " of size " << Fio->file_size(fname_out) << endl;


	delete [] Table;
	for (h = 0; h < nb_files; h++) {
		delete [] T[h];
	}
	delete [] Header_cols;


	FREE_int(Nb_r);
	FREE_int(Nb_c);
	FREE_pvoid((void **) T);


	if (f_v) {
		cout << "csv_file_support::do_csv_file_concatenate done" << endl;
	}
}

void csv_file_support::do_csv_file_concatenate_from_mask(
		std::string &fname_in_mask,
		int N_min, int length,
		std::string &fname_out,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::do_csv_file_concatenate_from_mask" << endl;
	}

	int nb_files;
	long int i;
	int N;

	N = length; //N_max - N_min + 1;

	nb_files = N;

	data_structures::spreadsheet *S;
	//int *identifier_column;

	S = new data_structures::spreadsheet[nb_files];
	//identifier_column = NEW_int(nb_files);

	data_structures::string_tools ST;



	for (i = 0; i < nb_files; i++) {


		std::string fname_in;

		fname_in = ST.printf_d(fname_in_mask, N_min + i);

		cout << "Reading table " << fname_in << endl;
		S[i].read_spreadsheet(fname_in, 0 /*verbose_level*/);
		cout << "Table " << fname_in << " has been read" << endl;

		if (false) {
			cout << "The " << i << "-th table is:" << endl;
			S[i].print_table(cout, false);
		}


	}

	{
		ofstream ost(fname_out);
		int j;
		int cnt = 0;
		int f_enclose_in_parentheses = false;

		ost << "Row,Case,File,Line,";
		S[0].print_table_row(0, f_enclose_in_parentheses, ost);
		for (i = 0; i < nb_files; i++) {
			//S[i].print_table(ost, false);
			for (j = 1; j < S[i].nb_rows; j++) {
				ost << cnt << ",";
				ost << cnt << ",";
				ost << i << ",";
				ost << j - 1 << ",";
				S[i].print_table_row(j, f_enclose_in_parentheses, ost);
				cnt++;
			}
		}
		ost << "END" << endl;
	}

	if (f_v) {
		cout << "Written file " << fname_out
				<< " of size " << Fio->file_size(fname_out) << endl;
	}


	if (f_v) {
		cout << "csv_file_support::do_csv_file_concatenate_from_mask done" << endl;
	}
}


void csv_file_support::do_csv_file_latex(
		std::string &fname,
		int f_produce_latex_header,
		int nb_lines_per_table,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::do_csv_file_latex" << endl;
	}

	data_structures::spreadsheet S;

	S.read_spreadsheet(fname, verbose_level);


	if (f_v) {
		cout << "csv_file_support::do_csv_file_latex "
				"S.nb_rows = " << S.nb_rows << endl;
		cout << "csv_file_support::do_csv_file_latex "
				"S.nb_cols = " << S.nb_cols << endl;
	}


	string author;
	string title;
	string extra_praeamble;


	title = "File";
	author = "Orbiter";




	string fname_out;
	data_structures::string_tools ST;

	fname_out = fname;
	ST.chop_off_extension(fname_out);
	fname_out += ".tex";

	{
		ofstream ost(fname_out);
		l1_interfaces::latex_interface L;

		//S.print_table_latex_all_columns(ost, false /* f_enclose_in_parentheses */);

		int *f_column_select;
		int j;

		f_column_select = NEW_int(S.nb_cols);
		for (j = 0; j < S.nb_cols; j++) {
			f_column_select[j] = true;
		}
		f_column_select[0] = false;


		if (f_produce_latex_header) {
			//L.head_easy(ost);
			L.head(ost,
				false /* f_book */,
				true /* f_title */,
				title, author,
				false /*f_toc */,
				false /* f_landscape */,
				false /* f_12pt */,
				false /* f_enlarged_page */,
				true /* f_pagenumbers */,
				extra_praeamble /* extras_for_preamble */);
		}

		S.print_table_latex(
				ost,
				f_column_select,
				false /* f_enclose_in_parentheses */,
				nb_lines_per_table);

		FREE_int(f_column_select);

		if (f_produce_latex_header) {
			L.foot(ost);
		}

	}
	cout << "Written file " << fname_out
			<< " of size " << Fio->file_size(fname_out) << endl;


	if (f_v) {
		cout << "csv_file_support::do_csv_file_select_rows done" << endl;
	}
}

void csv_file_support::prepare_tables_for_users_guide(
		std::vector<std::string> &tbl_fname,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::prepare_tables_for_users_guide" << endl;
	}

	int h;

	for (h = 0; h < tbl_fname.size(); h++) {
		prepare_table_for_users_guide(
				tbl_fname[h], false /* f_general */,
				verbose_level);
	}
	if (f_v) {
		cout << "csv_file_support::prepare_tables_for_users_guide done" << endl;
	}
}


void csv_file_support::prepare_general_tables_for_users_guide(
		std::vector<std::string> &tbl_fname,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::prepare_general_tables_for_users_guide" << endl;
	}

	int h;

	for (h = 0; h < tbl_fname.size(); h++) {
		prepare_table_for_users_guide(
				tbl_fname[h], true /* f_general */,
				verbose_level);
	}
	if (f_v) {
		cout << "csv_file_support::prepare_general_tables_for_users_guide done" << endl;
	}
}


void csv_file_support::prepare_table_for_users_guide(
		std::string &fname_csv,
		int f_general,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::prepare_tables_for_users_guide" << endl;
	}



	data_structures::string_tools ST;

	std::string *col_label;
	std::string *Table;
	int m, n;

	if (f_v) {
		cout << "csv_file_support::prepare_tables_for_users_guide "
				"before read_table_of_strings_and_drop_quotes" << endl;
	}

	read_table_of_strings_and_drop_quotes(
			fname_csv, col_label,
			Table, m, n,
			verbose_level);

	if (f_v) {
		cout << "csv_file_support::prepare_tables_for_users_guide "
				"after read_table_of_strings_and_drop_quotes" << endl;
	}
	if (f_v) {
		cout << "csv_file_support::prepare_tables_for_users_guide "
				"found table of size " << m << " x " << n << endl;
	}


	delete [] col_label;



	std::string label;
	std::string title;


	label = Table[0 * n + 0];
	title = Table[1 * n + 0];
	if (f_v) {
		cout << "csv_file_support::prepare_tables_for_users_guide label = " << label << endl;
		cout << "csv_file_support::prepare_tables_for_users_guide title = " << title << endl;
	}

	string latex_columns_ug;
	string latex_columns_ws;
	string header_ug;
	string header_ws;

	int h0;

	if (f_general) {
		int j;

		h0 = 4;

		latex_columns_ug = "";
		for (j= 0; j < n; j++) {
			latex_columns_ug += Table[2 * n + j] + "|";
		}
		header_ug = "";
		for (j= 0; j < n; j++) {
			header_ug += Table[3 * n + j];
			if (j < n - 1) {
				header_ug += " & ";
			}
		}
		header_ws = header_ug;


		if (n == 3) {
			latex_columns_ws = "p{3cm}|p{2cm}|p{6.3cm}|";
		}
		else if (n == 4) {
			latex_columns_ws = "p{1cm}|p{4cm}|p{2cm}|p{3.9cm}|";
		}
#if 0
		if (n == 3) {
			//latex_columns_ug = "X|p{2cm}|X|";
			latex_columns_ws = "p{3cm}|p{2cm}|p{6.3cm}|";
			//header_ug = "Command & Arguments & Purpose ";
			//header_ws = header_ug;
		}
		else if (n == 4) {
			latex_columns_ug = "X|p{4cm}|X|X|";
			latex_columns_ws = "p{1cm}|p{4cm}|p{2cm}|p{3.9cm}|";
			header_ug = "$q$ & Polynomial & Numerical & Relation ";
			header_ws = header_ug;
		}
		else {
			cout << "number of columns must be either 2 or 3. Number of columns is = " << n << endl;
		}
#endif

	}
	else {
		h0 = 2;
		if (n == 3) {
			latex_columns_ug = "X|p{2cm}|X|";
			latex_columns_ws = "p{3cm}|p{2cm}|p{6.3cm}|";
			header_ug = "Command & Arguments & Purpose ";
			header_ws = header_ug;
		}
		else if (n == 4) {
			latex_columns_ug = "X|p{4cm}|X|X|";
			latex_columns_ws = "p{1cm}|p{4cm}|p{2cm}|p{3.9cm}|";
			header_ug = "$q$ & Polynomial & Numerical & Relation ";
			header_ws = header_ug;
		}
		else {
			cout << "number of columns must be either 2 or 3. "
					"Number of columns is = " << n << endl;
		}
	}

	// for users_guide:
	{
		string fname_out;

		fname_out = fname_csv;
		ST.chop_off_extension(fname_out);
		fname_out += "_ug.tex";

		ofstream ost(fname_out);
		int h, j;

		ost << "\\begin{table}" << endl;

		if (f_general) {
			ost << "\\begin{tcolorbox}[tabularx={" << latex_columns_ug << "},enhanced,fonttitle=\\bfseries\\large,fontupper=\\normalsize\\sffamily," << endl;
			ost << "colback=yellow!10!white,colframe=green!50!black,colbacktitle=blue!30!white," << endl;
			ost << "coltitle=black,title=" << title << "]" << endl;
			ost << "\\hline" << endl;
			ost << header_ug << "\\\\" << endl;

		}
		else {

			ost << "\\begin{tcolorbox}[tabularx={" << latex_columns_ug << "},enhanced,fonttitle=\\bfseries\\large,fontupper=\\normalsize\\sffamily," << endl;
			ost << "colback=yellow!10!white,colframe=red!50!black,colbacktitle=blue!30!white," << endl;
			ost << "coltitle=black,title=" << title << "]" << endl;
			ost << "\\hline" << endl;
			ost << header_ug << "\\\\" << endl;
		}
		ost << "\\hline" << endl;
		ost << "\\hline" << endl;

		for (h = h0; h < m; h++) {
			for (j = 0; j < n; j++) {
				ost << Table[h * n + j];
				if (j < n - 1) {
					ost << " & ";
				}
			}
			ost << "\\\\" << endl;
			ost << "\\hline" << endl;
		}
		ost << "\\end{tcolorbox}" << endl;
		ost << "\\caption{\\label{" << label << "}" << title << "}" << endl;
		ost << "\\end{table}" << endl;

	}

	// for ws:
	{
		string fname_out;

		fname_out = fname_csv;
		ST.chop_off_extension(fname_out);
		fname_out += "_ws.tex";

		ofstream ost(fname_out);
		int h, j;

		ost << "\\begin{table}[t]" << endl;
		ost << "\\tbl{\\label{" << label << "}}" << endl;
		ost << "{\\begin{tcolorbox}[tabularx={" << latex_columns_ws << "},enhanced,fonttitle=\\bfseries\\large,fontupper=\\normalsize\\sffamily," << endl;
		ost << "colback=yellow!10!white,colframe=red!50!black,colbacktitle=blue!30!white," << endl;
		ost << "coltitle=black,title=" << title << "]" << endl;
		ost << "\\hline" << endl;
		ost << header_ws << "\\\\" << endl;
		ost << "\\hline" << endl;
		ost << "\\hline" << endl;

		for (h = h0; h < m; h++) {
			for (j = 0; j < n; j++) {
				ost << Table[h * n + j];
				if (j < n - 1) {
					ost << " & ";
				}
			}
			ost << "\\\\" << endl;
			ost << "\\hline" << endl;
		}

		ost << "\\end{tcolorbox}}" << endl;
		ost << "\\end{table}" << endl;

	}


	if (f_v) {
		cout << "csv_file_support::prepare_tables_for_users_guide done" << endl;
	}
}


void csv_file_support::prepare_tables_general(
		std::string &fnames,
		std::string &col_captions,
		std::string &latex_columns,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::prepare_tables_general" << endl;
	}

	miscellaneous::data_structures::string_tools ST;
	std::vector<std::string> tbl_fname;

	ST.parse_comma_separated_list(
			fnames, tbl_fname,
			0 /*verbose_level*/);

	if (f_v) {
		cout << "csv_file_support::prepare_tables_general "
				"the list of files has size " << tbl_fname.size() << endl;
		cout << "csv_file_support::prepare_tables_general "
				"the list of files has size "
				"after parsing, the file list is:" << endl;
		int i;
		for (i = 0; i < tbl_fname.size(); i++) {
			cout << i << " : " << tbl_fname[i] << endl;
		}
	}


	int h;

	for (h = 0; h < tbl_fname.size(); h++) {
		prepare_table_tcolorbox(
				tbl_fname[h],
				col_captions,
				latex_columns,
				verbose_level);
	}
	if (f_v) {
		cout << "csv_file_support::prepare_tables_general done" << endl;
	}
}


void csv_file_support::prepare_table_tcolorbox(
		std::string &fname_csv,
		std::string &col_captions,
		std::string &latex_columns,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::prepare_table_tcolorbox" << endl;
	}

	miscellaneous::data_structures::string_tools ST;
	std::vector<std::string> tbl_col_captions;

	ST.parse_comma_separated_list(
			col_captions, tbl_col_captions,
			0 /*verbose_level*/);

	if (f_v) {
		cout << "csv_file_support::prepare_table_tcolorbox "
				"the list of files has size " << tbl_col_captions.size() << endl;
		cout << "csv_file_support::prepare_table_tcolorbox "
				"the list of files has size "
				"after parsing, the file list is:" << endl;
		int i;
		for (i = 0; i < tbl_col_captions.size(); i++) {
			cout << i << " : " << tbl_col_captions[i] << endl;
		}
	}


	//data_structures::string_tools ST;

	std::string *col_label;
	std::string *Table;
	int m, n;

	if (f_v) {
		cout << "csv_file_support::prepare_table_tcolorbox "
				"before read_table_of_strings_and_drop_quotes" << endl;
	}

	read_table_of_strings_and_drop_quotes(
			fname_csv, col_label,
			Table, m, n,
			verbose_level);

	if (f_v) {
		cout << "csv_file_support::prepare_table_tcolorbox "
				"after read_table_of_strings_and_drop_quotes" << endl;
	}
	if (f_v) {
		cout << "csv_file_support::prepare_table_tcolorbox "
				"found table of size " << m << " x " << n << endl;
	}


	delete [] col_label;


	if (tbl_col_captions.size() != n) {
		cout << "csv_file_support::prepare_table_tcolorbox "
				"number of columns does not match" << endl;
		cout << "tbl_col_captions.size()=" << tbl_col_captions.size() << endl;
		cout << "n=" << n << endl;
		exit(1);
	}

	std::string label;
	std::string title;


	label = Table[0 * n + 0];
	title = Table[1 * n + 0];
	if (f_v) {
		cout << "csv_file_support::prepare_table_tcolorbox label = " << label << endl;
		cout << "csv_file_support::prepare_table_tcolorbox title = " << title << endl;
	}

	string latex_columns_ug;
	string header_ug;


	latex_columns_ug = latex_columns; // "p{8cm}|X|X|";

	int i;
	header_ug = tbl_col_captions[0];
	for (i = 1; i < tbl_col_captions.size(); i++) {
		header_ug += " & " + tbl_col_captions[i];
	}


	int h0;

	h0 = 2;



	{
		string fname_out;

		fname_out = fname_csv;
		ST.chop_off_extension(fname_out);
		fname_out += "_tcolorbox.tex";

		ofstream ost(fname_out);
		int h, j;

		//ost << "\\begin{table}" << endl;


		ost << "\\begin{tcolorbox}[tabularx={" << latex_columns_ug << "},enhanced,fonttitle=\\bfseries\\large,fontupper=\\normalsize\\sffamily," << endl;
			ost << "colback=yellow!10!white,colframe=red!50!black,colbacktitle=blue!30!white," << endl;
			ost << "coltitle=black,title=" << title << "]" << endl;
			ost << "\\hline" << endl;
			ost << header_ug << "\\\\" << endl;

		ost << "\\hline" << endl;
		ost << "\\hline" << endl;

		for (h = h0; h < m; h++) {
			for (j = 0; j < n; j++) {
				ost << Table[h * n + j];
				if (j < n - 1) {
					ost << " & ";
				}
			}
			ost << "\\\\" << endl;
			ost << "\\hline" << endl;
		}
		ost << "\\end{tcolorbox}" << endl;


		//ost << "\\caption{\\label{" << label << "}" << title << "}" << endl;
		//ost << "\\end{table}" << endl;

	}



	if (f_v) {
		cout << "csv_file_support::prepare_table_tcolorbox done" << endl;
	}
}


void csv_file_support::read_csv_file_and_tally(
		std::string &fname, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::read_csv_file_and_tally" << endl;
	}

	long int *M;
	int m, n;

	lint_matrix_read_csv(fname, M, m, n, verbose_level);

	if (f_v) {
		cout << "The matrix has size " << m << " x " << n << endl;
	}

	data_structures::tally T;

	T.init_lint(M, m * n, true, 0);
	cout << "tally:" << endl;
	T.print(true);
	cout << endl;


	data_structures::set_of_sets *SoS;
	int *types;
	int nb_types;
	int i;

	SoS = T.get_set_partition_and_types(
			types, nb_types, verbose_level);

	cout << "fibers:" << endl;
	for (i = 0; i < nb_types; i++) {
		cout << i << " : " << types[i] << " : " << SoS->Set_size[i] << " : ";
		Lint_vec_print(cout, SoS->Sets[i], SoS->Set_size[i]);
		cout << endl;
	}

	//cout << "set partition:" << endl;
	//SoS->print_table();

	FREE_lint(M);

	if (f_v) {
		cout << "csv_file_support::read_csv_file_and_tally done" << endl;
	}
}


void csv_file_support::tally_column(
		std::string &fname, std::string &column, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::tally_column" << endl;
	}

	miscellaneous::orbiter_kernel_system::file_io Fio;

	miscellaneous::data_structures::set_of_sets *SoS;

	if (f_v) {
		cout << "csv_file_support::tally_column "
				"before Fio.Csv_file_support->read_column_as_set_of_sets" << endl;
	}
	Fio.Csv_file_support->read_column_as_set_of_sets(
			fname,
			column,
			SoS,
			verbose_level);
	if (f_v) {
		cout << "csv_file_support::tally_column "
				"after Fio.Csv_file_support->read_column_as_set_of_sets" << endl;
	}

	if (f_v) {
		cout << "csv_file_support::tally_column "
				"SoS=" << endl;
		SoS->print();
	}

	if (!SoS->has_constant_size_property()) {
		cout << "csv_file_support::tally_column !SoS->has_constant_size_property()" << endl;
		exit(1);
	}
	int m, n;
	int i, j;

	m = SoS->nb_sets;
	n = SoS->get_constant_size();

	int *Data;

	Data = NEW_int(m * n);
	for (i = 0; i < m; i++) {
		for (j = 0; j < n; j++) {
			Data[i * n + j] = SoS->Sets[i][j];
		}
	}




	data_structures::tally_vector_data T;

	T.init(Data, m, n, 0);

	if (f_v) {
		cout << "csv_file_support::tally_column tally_vector_data:" << endl;
		T.print();
		cout << endl;
	}


	data_structures::set_of_sets *SoS_fibers;

	SoS_fibers = T.get_set_partition(verbose_level);

	cout << "fibers:" << endl;
	cout << "type : value : frequency : row indices" << endl;
	for (i = 0; i < SoS_fibers->nb_sets; i++) {


		int f; //, value;

		f = T.type_first[i];
		//l = T.Frequency[i];

		//value = T.data[T.sorting_perm_inv[f + 0]];

		cout << i << " : ";
		Int_vec_print(cout, Data + T.sorting_perm_inv[f + 0] * n, n);
		cout << " : " << SoS_fibers->Set_size[i] << " : ";
		Lint_vec_print(cout, SoS_fibers->Sets[i], SoS_fibers->Set_size[i]);
		cout << endl;
	}


	{

		int f_add_local_counter = true;


		data_structures::spreadsheet S;

		S.read_spreadsheet(fname, 0/*verbose_level - 1*/);

		for (i = 0; i < SoS_fibers->nb_sets; i++) {

			int f, value;

			f = T.type_first[i];
			value = Data[T.sorting_perm_inv[f + 0] * n + 0];

			string fname_out;

			miscellaneous::data_structures::string_tools String;

			fname_out = fname;

			String.chop_off_extension(
					fname_out);


			fname_out += "_" + column + std::to_string(value) + ".csv";

			S.print_table_with_row_subset_lint(
					SoS_fibers->Sets[i], SoS_fibers->Set_size[i], fname_out,
					f_add_local_counter,
					verbose_level);
		}

	}

	int nb_rows;
	int nb_cols;
	string *Table;

	nb_rows = SoS_fibers->nb_sets;
	nb_cols = 4;

	Table = new std::string [nb_rows * nb_cols];
	for (i = 0; i < SoS_fibers->nb_sets; i++) {

		int f;

		f = T.type_first[i];

		Table[i * nb_cols + 0] = std::to_string(i);
		Table[i * nb_cols + 1] = "\"" + Int_vec_stringify(Data + T.sorting_perm_inv[f + 0] * n, n) + "\"";
		Table[i * nb_cols + 2] = std::to_string(SoS_fibers->Set_size[i]);
		Table[i * nb_cols + 3] = "\"" + Lint_vec_stringify(SoS_fibers->Sets[i], SoS_fibers->Set_size[i]) + "\"";
	}


	if (n == 1) {
		string s;

		int nb;


		nb = 0;
		for (i = 0; i < SoS_fibers->nb_sets; i++) {

			int f;
			f = T.type_first[i];

			nb += SoS_fibers->Set_size[i];
			s += "\\frac{" + std::to_string(SoS_fibers->Set_size[i]) + "}{" + std::to_string(Data[T.sorting_perm_inv[f + 0]]) + "}";
			if (i < SoS_fibers->nb_sets - 1) {
				s += " + ";
			}
		}

		cout << "statistic: " << nb << " objects " << s << endl;

	}


	if (n == 1) {
		string s;

		int nb;


		nb = 0;
		for (i = 0; i < SoS_fibers->nb_sets; i++) {

			int f;
			f = T.type_first[i];

			nb += SoS_fibers->Set_size[i];
			s += std::to_string(SoS_fibers->Set_size[i]) + "/" + std::to_string(Data[T.sorting_perm_inv[f + 0]]);
			if (i < SoS_fibers->nb_sets - 1) {
				s += " + ";
			}
		}

		cout << "fractions: " << nb << " objects " << s << endl;

	}


	std::string Col_headings[4];

	Col_headings[0] = "IDX";
	Col_headings[1] = "TYPE";
	Col_headings[2] = "NB";
	Col_headings[3] = "POSITIONS";

	string fname_tally;

	fname_tally = fname;


	miscellaneous::data_structures::string_tools String;

	String.chop_off_extension(
			fname_tally);

	fname_tally += "_tally_" + column + ".csv";


	Fio.Csv_file_support->write_table_of_strings_with_col_headings(
			fname_tally,
			nb_rows, nb_cols, Table,
			Col_headings,
			verbose_level);

	delete [] Table;

	if (f_v) {
		cout << "csv_file_support::tally_column "
				"written file " << fname_tally << " of size "
				<< Fio.file_size(fname_tally) << endl;
	}




	//cout << "set partition:" << endl;
	//SoS->print_table();

	FREE_int(Data);
	FREE_OBJECT(SoS);
	FREE_OBJECT(SoS_fibers);

	if (f_v) {
		cout << "csv_file_support::tally_column done" << endl;
	}
}



void csv_file_support::grade_statistic_from_csv(
		std::string &fname_csv,
		int f_midterm1, std::string &midterm1_label,
		int f_midterm2, std::string &midterm2_label,
		int f_final, std::string &final_label,
		int f_oracle_grade, std::string &oracle_grade_label,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::grade_statistic_from_csv" << endl;
	}

	data_structures::spreadsheet S;

	S.read_spreadsheet(fname_csv, verbose_level);


	if (f_v) {
		cout << "csv_file_support::grade_statistic_from_csv "
				"S.nb_rows = " << S.nb_rows << endl;
		cout << "csv_file_support::grade_statistic_from_csv "
				"S.nb_cols = " << S.nb_cols << endl;
	}

	int m1_idx, m2_idx, f_idx, o_idx;

	m1_idx = S.find_column(midterm1_label);
	m2_idx = S.find_column(midterm2_label);
	f_idx = S.find_column(final_label);
	o_idx = S.find_column(oracle_grade_label);

	int *M1_score;
	int *M2_score;
	int *F_score;
	std::string *O_grade;
	int i, j, a;

	M1_score = NEW_int(S.nb_rows);
	M2_score = NEW_int(S.nb_rows);
	F_score = NEW_int(S.nb_rows);
	O_grade = new string[S.nb_rows];

	for (i = 0; i < S.nb_rows - 1; i++) {
		M1_score[i] = S.get_lint(i + 1, m1_idx);
		M2_score[i] = S.get_lint(i + 1, m2_idx);
		F_score[i] = S.get_lint(i + 1, f_idx);
		S.get_string(O_grade[i], i + 1, o_idx);
	}

	int m1_count_dec[10];
	int m2_count_dec[10];
	int f_count_dec[10];

	Int_vec_zero(m1_count_dec, 10);
	Int_vec_zero(m2_count_dec, 10);
	Int_vec_zero(f_count_dec, 10);

	for (i = 0; i < S.nb_rows - 1; i++) {
		a = M1_score[i];
		j = a / 10;
		if (j >= 10) {
			j = 0;
		}
		if (j < 0) {
			j = 0;
		}
		m1_count_dec[j]++;
	}

	for (i = 0; i < S.nb_rows - 1; i++) {
		a = M2_score[i];
		j = a / 10;
		if (j >= 10) {
			j = 9;
		}
		if (j < 0) {
			j = 0;
		}
		m2_count_dec[j]++;
	}

	for (i = 0; i < S.nb_rows - 1; i++) {
		a = F_score[i];
		j = a / 10;
		if (j >= 10) {
			j = 9;
		}
		if (j < 0) {
			j = 0;
		}
		f_count_dec[j]++;
	}

	int *T;

	T = NEW_int(10 * 3);
	for (i = 0; i < 10; i++) {
		T[i * 3 + 0] = m1_count_dec[i];
		T[i * 3 + 1] = m2_count_dec[i];
		T[i * 3 + 2] = f_count_dec[i];
	}

	string fname_summary;

	data_structures::string_tools ST;


	fname_summary = fname_csv;
	ST.chop_off_extension(fname_summary);
	fname_summary += "_summary.csv";

	int_matrix_write_csv(fname_summary, T, 10, 3);

	if (f_v) {
		cout << "Written file " << fname_summary
				<< " of size " << Fio->file_size(fname_summary) << endl;
	}




	if (f_v) {
		cout << "csv_file_support::grade_statistic_from_csv done" << endl;
	}
}


void csv_file_support::csv_file_sort_rows(
		std::string &fname,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::csv_file_sort_rows "
				"fname = "<< fname << endl;
	}

	int *M;
	int m, n;


	int_matrix_read_csv(
				fname, M,
			m, n, verbose_level);

	data_structures::int_matrix *I;

	I = NEW_OBJECT(data_structures::int_matrix);
	I->allocate(m, n);

	int i, j, a;

	for (i = 0; i < m; i++) {
		for (j = 0; j < n; j++) {
			a = M[i * n + j];
			I->M[i * n + j] = a;
		}
	}


	I->sort_rows(verbose_level);

	string fname2;
	data_structures::string_tools ST;

	fname2 = fname;

	ST.chop_off_extension_and_path(fname2);

	fname2 += "_sorted.csv";

	int_matrix_write_csv(fname2, I->M, m, n);

	cout << "written file "
		<< fname << " of size " << Fio->file_size(fname) << endl;


	if (f_v) {
		cout << "csv_file_support::csv_file_sort_rows done" << endl;
	}
}

void csv_file_support::csv_file_sort_rows_and_remove_duplicates(
		std::string &fname,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::csv_file_sort_rows_and_remove_duplicates "
				"fname = "<< fname << endl;
	}

	int *M;
	int m, n;


	int_matrix_read_csv(
				fname, M,
			m, n, verbose_level);

	data_structures::int_matrix *I;

	I = NEW_OBJECT(data_structures::int_matrix);
	I->allocate(m, n);

	int i, j, a;

	for (i = 0; i < m; i++) {
		for (j = 0; j < n; j++) {
			a = M[i * n + j];
			I->M[i * n + j] = a;
		}
	}


	I->sort_rows(verbose_level);

	I->remove_duplicates(verbose_level);

	string fname2;
	data_structures::string_tools ST;

	fname2 = fname;

	ST.chop_off_extension_and_path(fname2);

	fname2 += "_sorted.csv";

	int_matrix_write_csv(fname2, I->M, I->m, n);

	cout << "written file "
		<< fname << " of size " << Fio->file_size(fname) << endl;


	if (f_v) {
		cout << "csv_file_support::csv_file_sort_rows_and_remove_duplicates done" << endl;
	}
}
#if 0
void csv_file_support::save_fibration(
		std::vector<std::vector<std::pair<int, int> > > &Fibration,
		std::string &fname, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::save_fibration" << endl;
	}

	data_structures::string_tools ST;
	string data_fname1;
	string data_fname2;
	data_structures::set_of_sets *File_idx;
	data_structures::set_of_sets *Obj_idx;
	int nb_sets;
	int *Sz;
	int i, j, l, a, b;

	nb_sets = Fibration.size();
	Sz = NEW_int(nb_sets);
	for (i = 0; i < nb_sets; i++) {
		Sz[i] = Fibration[i].size();
	}

	File_idx = NEW_OBJECT(data_structures::set_of_sets);
	Obj_idx = NEW_OBJECT(data_structures::set_of_sets);

	File_idx->init_basic_with_Sz_in_int(
			INT_MAX /* underlying_set_size */,
				nb_sets, Sz, verbose_level);

	Obj_idx->init_basic_with_Sz_in_int(
			INT_MAX /* underlying_set_size */,
				nb_sets, Sz, verbose_level);

	for (i = 0; i < nb_sets; i++) {
		l = Fibration[i].size();
		for (j = 0; j < l; j++) {
			a = Fibration[i][j].first;
			b = Fibration[i][j].second;
			File_idx->Sets[i][j] = a;
			Obj_idx->Sets[i][j] = b;
		}
	}


	data_fname1.assign(fname);
	ST.replace_extension_with(data_fname1, "1.csv");

	data_fname2.assign(fname);
	ST.replace_extension_with(data_fname2, "2.csv");

	if (f_v) {
		cout << "csv_file_support::save_fibration "
				"before File_idx->save_csv" << endl;
	}
	File_idx->save_csv(data_fname1, true, verbose_level);

	if (f_v) {
		cout << "csv_file_support::save_fibration "
				"before Obj_idx->save_csv" << endl;
	}
	Obj_idx->save_csv(data_fname2, true, verbose_level);
	if (f_v) {
		cout << "csv_file_support::save_fibration "
				"after Obj_idx->save_csv" << endl;
	}


	if (f_v) {
		cout << "Written file " << data_fname1
				<< " of size " << Fio->file_size(data_fname1) << endl;
		cout << "Written file " << data_fname2
				<< " of size " << Fio->file_size(data_fname2) << endl;
	}

	FREE_int(Sz);
	FREE_OBJECT(File_idx);
	FREE_OBJECT(Obj_idx);

	if (f_v) {
		cout << "csv_file_support::save_fibration done" << endl;
	}
}


void csv_file_support::save_cumulative_canonical_labeling(
		std::vector<std::vector<int> > &Cumulative_canonical_labeling,
		std::string &fname, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::save_cumulative_canonical_labeling" << endl;
	}
	//string_tools ST;
	string canonical_labeling_fname;
	int canonical_labeling_len;
	int u, v;
	long int *M;

	if (Cumulative_canonical_labeling.size()) {
		canonical_labeling_len = Cumulative_canonical_labeling[0].size();
	}
	else {
		canonical_labeling_len = 0;
	}

	canonical_labeling_fname.assign(fname);
	//ST.replace_extension_with(canonical_labeling_fname, "_can_lab.csv");


	M = NEW_lint(Cumulative_canonical_labeling.size() * canonical_labeling_len);
	for (u = 0; u < Cumulative_canonical_labeling.size(); u++) {
		for (v = 0; v < canonical_labeling_len; v++) {
			M[u * canonical_labeling_len + v] = Cumulative_canonical_labeling[u][v];
		}
	}
	lint_matrix_write_csv(
			canonical_labeling_fname,
			M, Cumulative_canonical_labeling.size(), canonical_labeling_len);

	if (f_v) {
		cout << "Written file " << canonical_labeling_fname
				<< " of size " << Fio->file_size(canonical_labeling_fname) << endl;
	}
	FREE_lint(M);

}

void csv_file_support::save_cumulative_ago(
		std::vector<long int> &Cumulative_Ago,
		std::string &fname, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::save_cumulative_ago" << endl;
	}
	string ago_fname;
	int u;
	long int *M;
	data_structures::string_tools ST;

	ago_fname.assign(fname);

	M = NEW_lint(Cumulative_Ago.size());
	for (u = 0; u < Cumulative_Ago.size(); u++) {
		M[u] = Cumulative_Ago[u];
	}

	string label;

	label.assign("Ago");

	lint_vec_write_csv(
			M, Cumulative_Ago.size(), ago_fname, label);

	data_structures::tally T;

	T.init_lint(M, Cumulative_Ago.size(), false, 0);
	if (f_v) {
		cout << "Written file " << ago_fname
				<< " of size " << Fio->file_size(ago_fname) << endl;
	}

	if (f_v) {
		cout << "Ago distribution: ";
		T.print(true);
		cout << endl;
	}

	string ago_fname1;

	ago_fname1.assign(ago_fname);
	ST.replace_extension_with(ago_fname1, "_ago_class_");
	T.save_classes_individually(ago_fname1);

	FREE_lint(M);

}

void csv_file_support::save_cumulative_data(
		std::vector<std::vector<int> > &Cumulative_data,
		std::string &fname, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::save_cumulative_data" << endl;
	}

	string data_fname;
	int data_len;
	int u, v;
	long int *M;

	if (Cumulative_data.size()) {
		data_len = Cumulative_data[0].size();
	}
	else {
		data_len = 0;
	}

	data_fname.assign(fname);

	M = NEW_lint(Cumulative_data.size() * data_len);
	for (u = 0; u < Cumulative_data.size(); u++) {
		for (v = 0; v < data_len; v++) {
			M[u * data_len + v] = Cumulative_data[u][v];
		}
	}
	lint_matrix_write_csv(
			data_fname,
			M, Cumulative_data.size(), data_len);

	if (f_v) {
		cout << "Written file " << data_fname
				<< " of size " << Fio->file_size(data_fname) << endl;
	}
	FREE_lint(M);

}
#endif

void csv_file_support::write_characteristic_matrix(
		std::string &fname,
		long int *data, int nb_rows, int data_sz, int nb_cols,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int *T;
	int i, j, h;

	T = NEW_int(nb_rows * nb_cols);

	Int_vec_zero(T, nb_rows * nb_cols);
	for (i = 0; i < nb_rows; i++) {
		for (h = 0; h < data_sz; h++) {
			j = data[i * data_sz + h];
			T[i * nb_cols + j] = 1;
		}

	}
	int_matrix_write_csv(
			fname, T,
			nb_rows,
			nb_cols);

	if (f_v) {
		cout << "csv_file_support::write_characteristic_matrix "
				"Written file " << fname << " of size " << Fio->file_size(fname) << endl;
	}
	FREE_int(T);


}

void csv_file_support::split_by_values(
		std::string &fname_in, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::split_by_values" << endl;
	}
	int *M;
	int *M2;
	int m, n, len, t, h, a;

	int_matrix_read_csv(
			fname_in, M, m, n, verbose_level);
	len = m * n;
	data_structures::tally T;

	T.init(M, m * n, false, 0);
	cout << "values in the file : ";
	T.print(false);
	cout << endl;

	M2 = NEW_int(len);
	for (t = 0; t < T.nb_types; t++) {
		Int_vec_zero(M2, len);
		a = T.data_sorted[T.type_first[t]];
		string fname;
		data_structures::string_tools ST;

		fname = fname_in;
		ST.chop_off_extension(fname);
		fname += "_value" + std::to_string(a) + ".csv";

		for (h = 0; h < len; h++) {
			if (M[h] == a) {
				M2[h] = 1;
			}
		}
		int_matrix_write_csv(fname, M2, m, n);
		if (f_v) {
			cout << "Written file " << fname
					<< " of size " << Fio->file_size(fname) << endl;
		}
	}
	FREE_int(M2);

	if (f_v) {
		cout << "csv_file_support::split_by_values done" << endl;
	}
}

void csv_file_support::change_values(
		std::string &fname_in, std::string &fname_out,
		std::string &input_values_label,
		std::string &output_values_label,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::change_values" << endl;
	}

	long int *input_values;
	int sz_input;
	long int *output_values;
	int sz_output;


	Get_lint_vector_from_label(
			input_values_label,
			input_values, sz_input, 0 /* verbose_level */);
	Get_lint_vector_from_label(
			output_values_label,
			output_values, sz_output, 0 /* verbose_level */);

	if (sz_input != sz_output) {
		cout << "csv_file_support::change_values sz_input != sz_output" << endl;
		exit(1);
	}

	int *M;
	long int *orig_pos;
	int m, n, len, h, a, b, idx;

	int_matrix_read_csv(fname_in, M, m, n, verbose_level);
	len = m * n;

	orig_pos = NEW_lint(sz_input);

	for (h = 0; h < sz_input; h++) {
		orig_pos[h] = h;
	}

	data_structures::sorting Sorting;

	Sorting.lint_vec_heapsort_with_log(input_values, orig_pos, sz_input);

	for (h = 0; h < len; h++) {
		a = M[h];

		if (Sorting.lint_vec_search(input_values, sz_input, a,
			idx, 0 /*verbose_level*/)) {
			b = output_values[orig_pos[idx]];
		}
		else {
			b = a;
		}
		M[h] = b;
	}

	int_matrix_write_csv(fname_out, M, m, n);
	if (f_v) {
		cout << "Written file " << fname_out
				<< " of size " << Fio->file_size(fname_out) << endl;
	}

	FREE_int(M);
	FREE_lint(orig_pos);
	FREE_lint(input_values);
	FREE_lint(output_values);

	if (f_v) {
		cout << "csv_file_support::change_values done" << endl;
	}
}

void csv_file_support::write_gedcom_file_as_csv(
		std::string &fname,
		std::vector<std::vector<std::string> > &Data,
	int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::write_gedcom_file_as_csv" << endl;
	}
	{
		ofstream f(fname);
		int len;
		int i;

		len = Data.size();
		f << "Row,C1,C2,C3" << endl;
		for (i = 0; i < len; i++) {
			f << i << "," << Data[i][0] << "," << "\"" << Data[i][1] << "\"" << "," << "\"" << Data[i][2] << "\"" << endl;
		}
		f << "END" << endl;
	}
	if (f_v) {
		cout << "Written file " << fname
				<< " of size " << Fio->file_size(fname) << endl;
	}
	if (f_v) {
		cout << "csv_file_support::write_gedcom_file_as_csv done" << endl;
	}

}

void csv_file_support::write_ancestry_indi(
		std::string &fname,
		std::vector<std::vector<std::string> > &Data,
		int nb_indi,
		data_structures::ancestry_indi **Individual,
	int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::write_ancestry_indi" << endl;
	}
	{
		int i;

		ofstream f(fname);

		f << "Row,ID,SEX,NAME,FAMC,FAMS,BIRTHDATE,DEATHDATE" << endl;
		for (i = 0; i < nb_indi; i++) {
			f << i
					<< "," << "\"" << Individual[i]->id << "\""
					<< "," << "\"" << Individual[i]->sex << "\""
					<< "," << "\"" << Individual[i]->name << "\""
					<< "," << "\"" << Individual[i]->famc << "\""
					<< "," << "\"" << Individual[i]->fams << "\""
					<< "," << "\"" << Individual[i]->birth_date << "\""
					<< "," << "\"" << Individual[i]->death_date << "\""
				<< endl;
		}
		f << "END" << endl;
	}

	if (f_v) {
		cout << "csv_file_support::write_ancestry_indi done" << endl;
	}
}


void csv_file_support::write_ancestry_family(
		std::string &fname,
		std::vector<std::vector<std::string> > &Data,
		int nb_indi,
		int nb_fam,
		data_structures::ancestry_indi **Individual,
		data_structures::ancestry_family **Family,
	int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::write_ancestry_family" << endl;
	}
	{
		int i;

		ofstream f(fname);

		f << "Row,IDX,ID,HUSB,HUSBIDX,HUSBFAMIDX,WIFE,WIFEIDX,WIFEFAMIDX,HUSBNAME,WIFENAME" << endl;
		for (i = 0; i < nb_fam; i++) {
			f << i
					<< "," << "\"" << Family[i]->idx << "\""
					<< "," << "\"" << Family[i]->id << "\""
					<< "," << "\"" << Family[i]->husband << "\""
					<< "," << "\"" << Family[i]->husband_index << "\""
					<< "," << "\"" << Family[i]->husband_family_index << "\""
					<< "," << "\"" << Family[i]->wife << "\""
					<< "," << "\"" << Family[i]->wife_index << "\""
					<< "," << "\"" << Family[i]->wife_family_index << "\"";
					if (Family[i]->husband_index >= 0) {
						f << "," << "\"" << Individual[Family[i]->husband_index]->name << "\"";
					}
					else {
						f << "," << "\"\"";

					}
					if (Family[i]->wife_index >= 0) {
						f << "," << "\"" << Individual[Family[i]->wife_index]->name << "\"";
					}
					else {
						f << "," << "\"\"";

					}
				f << endl;
		}
		f << "END" << endl;
	}

	if (f_v) {
		cout << "csv_file_support::write_ancestry_family done" << endl;
	}
}


#if 0
std::string id;
std::string name;
std::string given_name;
std::string sur_name;
std::string sex;
std::string famc;
std::string fams;
std::string birth_date;
std::string death_date;


int idx;

int start;
int length;
std::string id;

std::string husband;
int husband_index;
int husband_family_index;

std::string wife;
int wife_index;
int wife_family_index;

std::vector<std::string> child;
std::vector<int> child_index;
std::vector<std::vector<int> > child_family_index;

std::vector<int> topo_downlink;
#endif


void csv_file_support::count_solutions_in_list_of_files(
		int nb_files, std::string *fname,
		std::string &col_label,
		int *&Nb_sol_per_file,
		int verbose_level)
// called from substructure_lifting_data::count_solutions
{
	int f_v = (verbose_level >= 1);
	int f_vv = (verbose_level >= 2);
	int f_vvv = (verbose_level >= 3);



	if (f_v) {
		cout << "csv_file_support::count_solutions_in_list_of_files: "
				"reading " << nb_files << " files" << endl;
		cout << "col_label = " << col_label << endl;
		cout << "verbose_level = " << verbose_level << endl;
	}


	int i, l, j, line_number;

	if (f_vv) {
		cout << "csv_file_support::count_solutions_in_list_of_files: the file names are:" << endl;
		for (i = 0; i < nb_files; i++) {
			cout << fname[i] << endl;
		}
	}


	Nb_sol_per_file = NEW_int(nb_files);

	for (i = 0; i < nb_files; i++) {
		if (f_vv) {
			cout << "csv_file_support::count_solutions_in_list_of_files: "
					"reading file number " << i << " / " << nb_files << " which is " << fname[i] << endl;
		}


		Nb_sol_per_file[i] = read_column_and_count_nb_sets(
				fname[i], col_label,
				verbose_level - 2);


		if (f_vv) {
			cout << "csv_file_support::count_solutions_in_list_of_files: "
					"reading file number " << i << " / " << nb_files << " which is " << fname[i]
					<< " nb_sol=" << Nb_sol_per_file[i] << endl;
		}

	}


#if 0
	long int *data;
	int nb_fail = 0;
	data_structures::string_tools ST;




	data = NEW_lint(solution_size);
	Nb_sol_per_file = NEW_int(nb_files);

	for (i = 0; i < nb_files; i++) {

		int the_case;

		the_case = List_of_cases[i];
		Nb_sol_per_file[i] = 0;

		{
			ifstream f(fname[i]);
			char *buf;
			long int a;
			char *p_buf;

			if (f_v) {
				cout << "reading file " << fname[i]
					<< " the_case = " << the_case << " of size "
					<< file_size(fname[i]) << endl;
			}
			if (file_size(fname[i]) <= 0) {
				cout << "file " << fname[i] << " does not exist" << endl;
				exit(1);
			}
			line_number = 0;
			while (true) {

				if (f.eof()) {
					break;
				}
				{
					string S;
					getline(f, S);

					l = S.length();


					buf = NEW_char(l + 1);

					//cout << "read line of length " << l << " : " << S << endl;
					for (j = 0; j < l; j++) {
						buf[j] = S[j];
					}
					buf[l] = 0;
				}
				if (false) {
					cout << "line " << line_number << " read: " << buf << endl;
				}

				p_buf = buf;


				ST.s_scan_lint(&p_buf, &a);

				// size of the set

				if (a == -1) {
					break;
				}

				for (j = 0; j < solution_size; j++) {
					ST.s_scan_lint(&p_buf, &a);
					data[j] = a;
				}


				if (f_has_final_test_function) {
					if (!(*final_test_function)(data, solution_size,
							final_test_data, verbose_level - 1)) {
						if (f_vvv) {
							cout << "file_io::count_solutions_in_list_of_files "
									"solution fails the final test, "
									"skipping" << endl;
						}
						nb_fail++;
						continue;
					}
				}

				FREE_char(buf);
				Nb_sol_per_file[i]++;

			}

		} // while

		if (f_v) {
			cout << "file " << fname[i] << " has " << Nb_sol_per_file[i]
				<< " solutions and " << nb_fail
				<< " false positives" << endl;
		}

	} // next i

	FREE_lint(data);
#endif



	if (f_v) {
		cout << "csv_file_support::count_solutions_in_list_of_files done" << endl;
	}
}


void csv_file_support::read_solutions_from_csv_file(
		std::string &fname, std::string &col_label,
	int &nb_solutions, long int *&Solutions, int &solution_size,
	int verbose_level)
// called from substructure_lifting_data::read_solutions_from_clique_finder
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "csv_file_support::read_solutions_from_csv_file" << endl;
		cout << "csv_file_support::read_solutions_from_csv_file trying to read file "
			<< fname << " of size " << Fio->file_size(fname) << endl;
	}

	if (Fio->file_size(fname) < 0) {
		cout << "csv_file_support::read_solutions_from_csv_file "
				"the file " << fname << " does not exist" << endl;
		return;
	}





	data_structures::set_of_sets *SoS;

	read_column_as_set_of_sets(
			fname, col_label,
			SoS,
			verbose_level - 2);


	nb_solutions = SoS->nb_sets;


	if (SoS->nb_sets == 0) {
		Solutions = NULL;
		solution_size = 0;

	}
	else {

		int i;

		Solutions = NEW_lint(nb_solutions * solution_size);

		solution_size = SoS->Set_size[0];
		Solutions = NEW_lint(nb_solutions * solution_size);
		for (i = 0; i < nb_solutions; i++) {
			Lint_vec_copy(SoS->Sets[i], Solutions + i * solution_size, solution_size);
		}
	}

	FREE_OBJECT(SoS);

	if (f_v) {
		cout << "csv_file_support::read_solutions_from_csv_file done" << endl;
	}
}





}}}}



