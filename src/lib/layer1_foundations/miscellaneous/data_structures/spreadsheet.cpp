// spreadsheet.cpp
// 
// Anton Betten
// July 18, 2012
//
// moved to GALOIS: March 15, 2013
//

#include "../../foundations.h"

using namespace std;


namespace orbiter {
namespace layer1_foundations {
namespace miscellaneous {
namespace data_structures {


spreadsheet::spreadsheet()
{
	Record_birth();
	tokens = NULL;
	nb_tokens = 0;

	line_start = NULL;
	line_size = NULL;
	nb_lines = 0;

	nb_rows = nb_cols = 0;
	Table = NULL;
}

spreadsheet::~spreadsheet()
{
	Record_death();
	int i;
	
	if (tokens) {
		for (i = 0; i < nb_tokens; i++) {
			FREE_char(tokens[i]);
		}
		FREE_pchar(tokens);
	}
	if (line_start) {
		FREE_int(line_start);
	}
	if (line_size) {
		FREE_int(line_size);
	}
	if (Table) {
		FREE_int(Table);
	}
}

void spreadsheet::init_set_of_sets(
		set_of_sets *S, int f_make_heading)
{
	int s, i, j, a, h, len, offset = 0;
	char str[1000];

	s = S->largest_set_size();
	if (f_make_heading) {
		spreadsheet::nb_rows = S->nb_sets + 1;
		offset = 1;
	}
	else {
		spreadsheet::nb_rows = S->nb_sets;
		offset = 0;
	}
	spreadsheet::nb_cols = s + 1;
	Table = NEW_int(nb_rows * nb_cols);
	for (i = 0; i < nb_rows * nb_cols; i++) {
		Table[i] = -1;
	}
	nb_tokens = nb_rows * nb_cols;
	tokens = NEW_pchar(nb_tokens + 1);

	h = 0;
	if (f_make_heading) {
		for (j = 0; j < s + 1; j++) {
			snprintf(str, 1000, "C%d", j);
			len = strlen(str);
			tokens[h] = NEW_char(len + 1);
			strcpy(tokens[h], str);
			Table[0 * nb_cols + j] = h;
			h++;
		}
	}
	for (i = 0; i < S->nb_sets; i++) {

		snprintf(str, 1000, "%ld", S->Set_size[i]);
		len = strlen(str);
		tokens[h] = NEW_char(len + 1);
		strcpy(tokens[h], str);
		Table[(i + offset) * nb_cols + 0] = h;
		h++;

		for (j = 0; j < S->Set_size[i]; j++) {
			a = S->Sets[i][j];
			
			snprintf(str, 1000, "%d", a);
			len = strlen(str);
			tokens[h] = NEW_char(len + 1);
			strcpy(tokens[h], str);
			Table[(i + offset) * nb_cols + 1 + j] = h;
			h++;

		}
	}
}

void spreadsheet::init_int_matrix(
		int nb_rows, int nb_cols, int *A)
{
	int i, len, a;
	char str[1000];
	
	spreadsheet::nb_rows = nb_rows;
	spreadsheet::nb_cols = nb_cols;
	Table = NEW_int(nb_rows * nb_cols);
	for (i = 0; i < nb_rows * nb_cols; i++) {
		Table[i] = -1;
	}
	nb_tokens = nb_rows * nb_cols;
	tokens = NEW_pchar(nb_tokens + 1);
	for (i = 0; i < nb_tokens; i++) {
		a = A[i];
		snprintf(str, 1000, "%d", a);
		len = strlen(str);
		tokens[i] = NEW_char(len + 1);
		strcpy(tokens[i], str);
		Table[i] = i;
	}
}

void spreadsheet::init_empty_table(
		int nb_rows, int nb_cols)
{
	int i;
	
	spreadsheet::nb_rows = nb_rows;
	spreadsheet::nb_cols = nb_cols;
	Table = NEW_int(nb_rows * nb_cols);
	for (i = 0; i < nb_rows * nb_cols; i++) {
		Table[i] = i;
	}
	nb_tokens = nb_rows * nb_cols;
	tokens = NEW_pchar(nb_tokens);
	for (i = 0; i < nb_tokens; i++) {
		tokens[i] = NULL;
	}
}

void spreadsheet::fill_entry_with_text(
		int row_idx,
		int col_idx, const char *text)
{
	int l, t;
	
	t = Table[row_idx * nb_cols + col_idx];
	if (tokens[t]) {
		//cout << "fill_column_with_text before FREE_char i="
		//<< i << " col_idx=" << col_idx << " t=" << t << endl;
		FREE_char(tokens[t]);
	}
	l = strlen(text);
	tokens[t] = NEW_char(l + 1);
	strcpy(tokens[t], text);
}

void spreadsheet::fill_entry_with_text(
		int row_idx,
		int col_idx, std::string &text)
{
	int l, t;

	t = Table[row_idx * nb_cols + col_idx];
	if (tokens[t]) {
		//cout << "fill_column_with_text before FREE_char i="
		//<< i << " col_idx=" << col_idx << " t=" << t << endl;
		FREE_char(tokens[t]);
	}
	l = text.size();
	tokens[t] = NEW_char(l + 1);
	strcpy(tokens[t], text.c_str());
}

void spreadsheet::set_entry_lint(
		int row_idx,
		int col_idx, long int val)
{
	int l, t;
	char str[1000];

	snprintf(str, sizeof(str), "%ld", val);

	t = Table[row_idx * nb_cols + col_idx];
	if (tokens[t]) {
		//cout << "fill_column_with_text before FREE_char i="
		//<< i << " col_idx=" << col_idx << " t=" << t << endl;
		FREE_char(tokens[t]);
	}
	l = strlen(str);
	tokens[t] = NEW_char(l + 1);
	strcpy(tokens[t], str);
}


void spreadsheet::fill_column_with_text(
		int col_idx,
		std::string *text, const char *heading)
{
	int i, l, t;
	
	for (i = 0; i < nb_rows; i++) {
		t = Table[i * nb_cols + col_idx];
		if (tokens[t]) {
			//cout << "fill_column_with_text before FREE_char i="
			//<< i << " col_idx=" << col_idx << " t=" << t << endl;
			FREE_char(tokens[t]);
		}
		if (i == 0) {
			l = strlen(heading);
			tokens[t] = NEW_char(l + 1);
			strcpy(tokens[t], heading);
		}
		else {
			l = text[i - 1].length();
			tokens[t] = NEW_char(l + 1);
			strcpy(tokens[t], text[i - 1].c_str());
		}
	}
}

void spreadsheet::fill_column_with_int(
		int col_idx,
		int *data, const char *heading)
{
	int i, l, t;
	char str[1000];
	
	for (i = 0; i < nb_rows; i++) {
		t = Table[i * nb_cols + col_idx];
		if (tokens[t]) {
			//cout << "fill_column_with_int before FREE_char i=" << i
			//<< " col_idx=" << col_idx << " t=" << t << endl;
			FREE_char(tokens[t]);
		}
		if (i == 0) {
			l = strlen(heading);
			tokens[t] = NEW_char(l + 1);
			strcpy(tokens[t], heading);
		}
		else {
			snprintf(str, 1000, "%d", data[i - 1]);
			l = strlen(str);
			tokens[t] = NEW_char(l + 1);
			strcpy(tokens[t], str);
		}
	}
}

void spreadsheet::fill_column_with_lint(
		int col_idx,
		long int *data, const char *heading)
{
	int i, l, t;
	char str[1000];

	for (i = 0; i < nb_rows; i++) {
		t = Table[i * nb_cols + col_idx];
		if (tokens[t]) {
			//cout << "fill_column_with_int before FREE_char i=" << i
			//<< " col_idx=" << col_idx << " t=" << t << endl;
			FREE_char(tokens[t]);
		}
		if (i == 0) {
			l = strlen(heading);
			tokens[t] = NEW_char(l + 1);
			strcpy(tokens[t], heading);
		}
		else {
			snprintf(str, sizeof(str), "%ld", data[i - 1]);
			l = strlen(str);
			tokens[t] = NEW_char(l + 1);
			strcpy(tokens[t], str);
		}
	}
}

void spreadsheet::fill_column_with_row_index(
		int col_idx, const char *heading)
{
	int i, l, t;
	char str[1000];
	
	for (i = 0; i < nb_rows; i++) {
		t = Table[i * nb_cols + col_idx];
		if (tokens[t]) {
			//cout << "fill_column_with_row_index before FREE_char i="
			//<< i << " col_idx=" << col_idx << " t=" << t << endl;
			FREE_char(tokens[t]);
		}
		if (i == 0) {
			l = strlen(heading);
			tokens[t] = NEW_char(l + 1);
			strcpy(tokens[t], heading);
		}
		else {
			snprintf(str, 1000, "%d", i - 1);
			l = strlen(str);
			tokens[t] = NEW_char(l + 1);
			strcpy(tokens[t], str);
		}
	}
}

void spreadsheet::add_token(
		const char *label)
{
	char **tokens2;
	int i, j, len;

	tokens2 = NEW_pchar(nb_tokens + 1);
	for (i = 0; i < nb_tokens; i++) {
		tokens2[i] = tokens[i];
	}
	len = strlen(label);
	tokens2[nb_tokens] = NEW_char(len + 1);
	for (i = 0, j = 0; i < len; i++) {
		if ((int)label[i] < 0) {
			cout << "spreadsheet::add_token negative character "
					<< (int) label[i] << endl;
		}
		else {
			tokens2[nb_tokens][j++] = label[i];
		}
	}
	tokens2[nb_tokens][j++] = 0;
	//strcpy(tokens2[nb_tokens], label);
	FREE_pchar(tokens);
	tokens = tokens2;
	nb_tokens++;
}

void spreadsheet::save(
		std::string &fname, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	orbiter_kernel_system::file_io Fio;


	{
	ofstream f(fname);
	print_table(f, false);
	f << "END" << endl;
	}
	if (f_v) {
		cout << "Written file " << fname << " of size "
				<< Fio.file_size(fname) << endl;
	}
}


void spreadsheet::read_spreadsheet(
		std::string &fname, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	//int f_vv = false; //(verbose_level >= 2);
	int i;
	orbiter_kernel_system::file_io Fio;

	if (f_v) {
		cout << "spreadsheet::read_spreadsheet reading file "
			<< fname << " of size " << Fio.file_size(fname) << endl;
	}
	

	
	if (f_v) {
		cout << "spreadsheet::read_spreadsheet before tokenize" << endl;
	}
	tokenize(fname, tokens, nb_tokens, 0 /*verbose_level - 1*/);
	if (f_v) {
		cout << "spreadsheet::read_spreadsheet after tokenize" << endl;
	}

	if (f_v) {
		cout << "spreadsheet::read_spreadsheet read file with "
				<< nb_tokens << " tokens" << endl;

		if (false) {
			for (i = 0; i < nb_tokens; i++) {
				cout << setw(6) << i << " : '" << tokens[i] << "'" << endl;
			}
		}
	}



	if (f_v) {
		cout << "spreadsheet::read_spreadsheet before find_rows" << endl;
	}
	find_rows(0 /*verbose_level - 2*/);

	if (f_v) {
		cout << "spreadsheet::read_spreadsheet Found "
				<< nb_lines << " lines" << endl;
	}
	
	if (false) {
		{
			int f, l, j;

			for (i = 0; i < nb_lines; i++) {
				f = line_start[i];
				l = line_size[i];
				cout << "Line " << i << " : ";
				for (j = 0; j < l; j++) {
					cout << "'" << tokens[f + j] << "'";
					if (j < l - 1) {
						cout << ", ";
					}
				}
				cout << endl;
			}
		}
	}

	int j;
	
	nb_rows = nb_lines;
	nb_cols = line_size[0];
	Table = NEW_int(nb_rows * nb_cols);
	for (i = 0; i < nb_rows; i++) {
		for (j = 0; j < nb_cols; j++) {
			Table[i * nb_cols + j] = -1;
		}
	}
	for (i = 0; i < nb_rows; i++) {
		for (j = 0; j < MINIMUM(nb_cols, line_size[i]); j++) {
			Table[i * nb_cols + j] = line_start[i] + j;
		}
	}

	if (false) {
		cout << "spreadsheet::read_spreadsheet" << endl;
		for (i = 0; i < nb_rows; i++) {
			for (j = 0; j < nb_cols; j++) {
				cout << "row " << i << " column " << j << " entry '"
						<< tokens[Table[i * nb_cols + j]] << "'" << endl;
			}
		}
	}
	
	if (f_v) {
		cout << "spreadsheet::read_spreadsheet reading file "
				<< fname << " of size " << Fio.file_size(fname)
				<< " done" << endl;
	}
	
}

void spreadsheet::print_table(
		std::ostream &ost, int f_enclose_in_parentheses)
{
	int i;
	
	//cout << "Table:" << endl;
	for (i = 0; i < nb_rows; i++) {
		print_table_row(i, f_enclose_in_parentheses, ost);
	}
}

void spreadsheet::print_table_latex_all_columns(
		std::ostream &ost, int f_enclose_in_parentheses)
{
	int i, j;
	int *f_column_select;

	f_column_select = NEW_int(nb_cols);
	for (j = 0; j < nb_cols; j++) {
		f_column_select[j] = true;
	}
	
	//cout << "Table:" << endl;
	ost << "\\begin{tabular}{|c|";
	for (j = 0; j < nb_cols; j++) {
		ost << "c|";
	}
	ost << "}" << endl;
	for (i = 0; i < nb_rows; i++) {
		print_table_row_latex(i,
				f_column_select, f_enclose_in_parentheses, ost);
	}
	ost << "\\end{tabular}" << endl;

	FREE_int(f_column_select);
}

void spreadsheet::print_table_latex(
		std::ostream &ost,
		int *f_column_select, int f_enclose_in_parentheses,
		int nb_lines_per_table)
{
	int I, i, j;
	int nb_r;
	

	nb_r = nb_rows - 1; // take away one because of header

	//cout << "Table:" << endl;
	for (I = 0; I < (nb_r + nb_lines_per_table - 1) / nb_lines_per_table; I++) {
		ost << "\\begin{tabular}[t]{|";
		for (j = 0; j < nb_cols; j++) {
			if (f_column_select[j]) {
				ost << "r|";
				//ost << "p{3cm}|";
			}
		}
		ost << "}" << endl;
		ost << "\\hline" << endl;

		print_table_row_latex(0,
				f_column_select,
				f_enclose_in_parentheses,
				ost);
		ost << "\\hline" << endl;
		ost << "\\hline" << endl;


		for (i = 0; i < nb_lines_per_table; i++) {
			if (1 + I * nb_lines_per_table + i < nb_rows) {
				print_table_row_latex(
						1 + I * nb_lines_per_table + i,
						f_column_select,
						f_enclose_in_parentheses,
						ost);
				ost << "\\hline" << endl;
			}
		}
		ost << "\\end{tabular}" << endl;
	}
}

void spreadsheet::print_table_with_row_subset_lint(
		long int *Rows, int nb_rows, std::string &fname_out,
		int f_add_local_counter,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "spreadsheet::print_table_with_row_subset_lint" << endl;
	}


	orbiter_kernel_system::file_io Fio;
	int i;

	ofstream ost(fname_out);

	ost << "Row,";
	if (f_add_local_counter) {
		ost << "Local,";
	}

	print_table_row(0, false, ost);
	for (i = 0; i < nb_rows; i++) {
		ost << i << ",";
		if (f_add_local_counter) {
			ost << i << ",";
		}
		print_table_row(Rows[i] + 1, false, ost);
	}
	ost << "END" << endl;

	if (f_v) {
		cout << "spreadsheet::print_table_with_row_subset_lint "
				"Written file " << fname_out
			<< " of size " << Fio.file_size(fname_out) << endl;
	}
}

void spreadsheet::print_table_with_row_subset(
		int *Rows, int nb_rows, std::string &fname_out,
		int f_add_local_counter,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "spreadsheet::print_table_with_row_subset" << endl;
	}


	long int *Rows_lint;
	int i;

	Rows_lint = NEW_lint(nb_rows);
	for (i = 0; i < nb_rows; i++) {
		Rows_lint[i] = Rows[i];
	}


	print_table_with_row_subset_lint(
			Rows_lint, nb_rows, fname_out,
			f_add_local_counter,
			verbose_level);

	FREE_lint(Rows_lint);

	orbiter_kernel_system::file_io Fio;

	if (f_v) {
		cout << "spreadsheet::print_table_with_row_subset "
				"Written file " << fname_out
			<< " of size " << Fio.file_size(fname_out) << endl;
	}
}


void spreadsheet::print_table_row(
		int row,
		int f_enclose_in_parentheses, std::ostream &ost)
{
	int j, t; //, h;
	
	if (row >= nb_rows) {
		cout << "spreadsheet::print_table_row row is out if range" << endl;
		cout << "row=" << row << endl;
		cout << "nb_rows=" << nb_rows << endl;
		exit(1);
	}

	//cout << "Row " << row << " : ";
	for (j = 0; j < nb_cols; j++) {
		t = Table[row * nb_cols + j];
		if (t >= 0) {
#if 0
			if (row == 0 && j == 0) {
				cout << "printing token '" << tokens[t] << "'" << endl;
				for (h = 0; h < 10; h++) {
					cout << h << " : " << (int) tokens[t][h] << endl;
				}
			}
#endif

#if 0
			int f_enclose;
			if (tokens[t][0] == '\"') {
				f_enclose = false;
			}
			else {
				f_enclose = true;
			}
			if (f_enclose) {
				ost << "\"";
			}
			if (tokens[t] == NULL) {
				cout << "spreadsheet::print_table_row token[t] == NULL, "
						"t = " << t << endl;
			}
			else {
				ost << tokens[t];
			}
			if (f_enclose) {
				ost << "\"";
			}
#else
			ost << tokens[t];
#endif
		}
		if (j < nb_cols - 1) {
			ost << ",";
		}
	}
	ost << endl;
}

void spreadsheet::print_table_row_latex(
		int row,
		int *f_column_select, int f_enclose_in_parentheses,
		ostream &ost)
{
	int j, t, l; //, h;
	int f_first = true;
	
	//cout << "Row " << row << " : ";
	//ost << row;
	for (j = 0; j < nb_cols; j++) {
		if (f_column_select[j]) {
			if (f_first) {
				f_first = false;
			}
			else {
				ost << " & ";
			}
			t = Table[row * nb_cols + j];
			if (t >= 0) {
	#if 0
				if (row == 0 && j == 0) {
					cout << "printing token '" << tokens[t] << "'" << endl;
					for (h = 0; h < 10; h++) {
						cout << h << " : " << (int) tokens[t][h] << endl;
					}
				}
	#endif
				if (f_enclose_in_parentheses) {
					ost << "\"";
				}
				if (tokens[t][0] == '"') {
					tokens[t][0] = ' ';
				}
				l = strlen(tokens[t]);
				if (tokens[t][l - 1] == '"') {
					tokens[t][l - 1] = ' ';
				}
				ost << tokens[t];
				if (f_enclose_in_parentheses) {
					ost << "\"";
				}
			}
		}
	}
	ost << "\\\\" << endl;
}

void spreadsheet::print_table_row_detailed(
		int row, std::ostream &ost)
{
	int j, t;
	
	ost << "Row " << row << " of the table is:" << endl;
	for (j = 0; j < nb_cols; j++) {
		ost << "Column " << j << " / " << nb_cols << " : ";
		t = Table[row * nb_cols + j];
		if (t >= 0) {
			ost << tokens[t];
		}
		if (j < nb_cols - 1) {
			ost << ",";
		}
		ost << endl;
	}
}

void spreadsheet::print_table_row_with_column_selection(
		int row,
		int f_enclose_in_parentheses,
		int *Col_selection, int nb_cols_selected,
		std::ostream &ost, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int col, h;
	//int f_enclose;

	if (f_v) {
		cout << "spreadsheet::print_table_row_with_column_selection" << endl;
	}
	//cout << "Row " << row << " : ";
	for (h = 0; h < nb_cols_selected; h++) {
		col = Col_selection[h];

		std::string str;

		get_string(str, row, col);

		if (f_v) {
			cout << "row " << row << " col " << col << " : " << str << endl;
		}

#if 0
		t = Table[row * nb_cols + j];
		if (t >= 0) {
#if 0
			if (row == 0 && j == 0) {
				cout << "printing token '" << tokens[t] << "'" << endl;
				for (h = 0; h < 10; h++) {
					cout << h << " : " << (int) tokens[t][h] << endl;
				}
			}
#endif
			if (tokens[t][0] == '\"') {
				f_enclose = false;
			}
			else {
				f_enclose = true;
			}
			if (f_enclose) {
				ost << "\"";
			}
			if (tokens[t] == NULL) {
				cout << "spreadsheet::print_table_row_with_column_selection token[t] == NULL, "
						"t = " << t << endl;
			}
			else {
				ost << tokens[t];
			}
			if (f_enclose) {
				ost << "\"";
			}
		}
#endif
		ost << str;
		if (h < nb_cols_selected - 1) {
			ost << ",";
		}
	}
	ost << endl;
}


void spreadsheet::print_table_with_row_selection(
		int *f_selected, std::ostream &ost)
{
	int i;
	
	//cout << "Table:" << endl;
	for (i = 0; i < nb_rows; i++) {
		if (!f_selected[i]) {
			continue;
		}
		print_table_row(i, false, ost);
	}
}

void spreadsheet::print_table_sorted(
		std::ostream &ost,
		const char *sort_by)
{
	int i, t, ii;
	int idx;
	int *perm;
	char **labels;
	sorting Sorting;
	
	idx = find_by_column(sort_by);
	perm = NEW_int(nb_rows - 1);
	labels = NEW_pchar(nb_rows - 1);
	for (i = 0; i < nb_rows - 1; i++) {
		perm[i] = i;
		t = Table[(i + 1) * nb_cols + idx];
		if (t >= 0) {
			if (tokens[t][0] == '"') {
				labels[i] = NEW_char(strlen(tokens[t]) + 1);
				strcpy(labels[i], tokens[t] + 1);
			}
			else {
				labels[i] = NEW_char(strlen(tokens[t]) + 1);
				strcpy(labels[i], tokens[t]);
			}
		}
		else {
			labels[i] = NEW_char(1);
			labels[i][0] = 0;
		}
	}
	
	Sorting.quicksort_array_with_perm(nb_rows - 1, (void **) labels, perm,
		string_tools_compare_strings, NULL /*void *data*/);

	
	//cout << "Table:" << endl;
	for (i = 0; i < nb_rows; i++) {
		if (i == 0) {
			ii = 0;
		}
		else {
			ii = perm[i - 1] + 1;
		}
		print_table_row(ii, false, ost);
	}
}


void spreadsheet::add_column_with_constant_value(
		const char *label, char *value)
{
	int i;

	reallocate_table();
	add_token(label);
	Table[0 * nb_cols + nb_cols - 1] = nb_tokens - 1;
	for (i = 1; i < nb_rows; i++) {
		add_token(value);
		Table[i * nb_cols + nb_cols - 1] = nb_tokens - 1;
	}
	
}

void spreadsheet::add_column_with_int(
		std::string &heading, int *Value)
{
	int i;
	char str[1000];

	reallocate_table();
	add_token(heading.c_str());
	Table[0 * nb_cols + nb_cols - 1] = nb_tokens - 1;
	for (i = 1; i < nb_rows; i++) {
		snprintf(str, 1000, "%d", Value[i - 1]);
		add_token(str);
		Table[i * nb_cols + nb_cols - 1] = nb_tokens - 1;
	}

}
void spreadsheet::add_column_with_text(
		std::string &heading, std::string *Value)
{
	int i;

	reallocate_table();
	add_token(heading.c_str());
	Table[0 * nb_cols + nb_cols - 1] = nb_tokens - 1;
	for (i = 1; i < nb_rows; i++) {
		add_token(Value[i - 1].c_str());
		Table[i * nb_cols + nb_cols - 1] = nb_tokens - 1;
	}

}

void spreadsheet::reallocate_table()
{
	int i, j;
	int *Table2;

	Table2 = NEW_int(nb_rows * (nb_cols + 1));
	
	for (i = 0; i < nb_rows; i++) {
		for (j = 0; j < nb_cols; j++) {
			Table2[i * (nb_cols + 1) + j] = Table[i * nb_cols + j];
		}
		Table2[i * (nb_cols + 1) + nb_cols] = -1;
	}
	FREE_int(Table);
	Table = Table2;
	nb_cols++;
}

void spreadsheet::reallocate_table_add_row()
{
	int i, j;
	int *Table2;

	Table2 = NEW_int((nb_rows + 1) * nb_cols);
	
	for (i = 0; i < nb_rows; i++) {
		for (j = 0; j < nb_cols; j++) {
			Table2[i * nb_cols + j] = Table[i * nb_cols + j];
		}
	}
	for (j = 0; j < nb_cols; j++) {
		Table2[nb_rows * nb_cols + j] = -1;
	}
	FREE_int(Table);
	Table = Table2;
	nb_rows++;
}

int spreadsheet::find_column(
		std::string &column_label)
// if the label ends in ..., we perform prefix match
{
	int l;

	l = column_label.length();
	if (l > 3) {
		if (column_label.substr(l - 3, l) == "...") {
			string beginning;

			beginning = column_label.substr(0, l - 3);
			return find_by_column_relaxed(beginning.c_str());
		}
	}
	return find_by_column(column_label.c_str());
}

int spreadsheet::find_by_column_relaxed(
		const char *join_by)
{
	int j, t, c; //, h;

	for (j = 0; j < nb_cols; j++) {
		t = Table[0 * nb_cols + j];
		if (t >= 0) {
			c = strncmp(tokens[t], join_by, strlen(join_by));
			//c = strcmp(tokens[t], join_by);
#if 0
			cout << "comparing '" << tokens[t] << "' with '"
					<< join_by << "' yields " << c << endl;
			for (h = 0; h < (int)strlen(join_by); h++) {
				cout << h << " : " << tokens[t][h] << " : "
						<< join_by[h] << endl;
			}
#endif
			if (c == 0) {
				return j;
			}
		}
	}
	cout << "spreadsheet::find_by_column_relaxed column '" << join_by << "' not found" << endl;
	cout << "The first row of the table is:" << endl;
	print_table_row_detailed(0, cout);

	for (j = 0; j < nb_cols; j++) {
		t = Table[0 * nb_cols + j];
		if (t >= 0) {
			c = strncmp(tokens[t], join_by, strlen(join_by));
			cout << "comparing '" << tokens[t] << "' with '"
					<< join_by << "' with number of characters=" << strlen(join_by) << " yields " << c << endl;
			int h;
			for (h = 0; h < strlen(join_by); h++) {
				cout << h << " : " << (int)(tokens[t][h]) << " : " << tokens[t][h] << " : " << join_by[h] << endl;
			}
		}
	}
	exit(1);
}


int spreadsheet::find_by_column(
		const char *join_by)
{
	int j, t, c; //, h;
	
	for (j = 0; j < nb_cols; j++) {
		t = Table[0 * nb_cols + j];
		if (t >= 0) {
			//c = strncmp(tokens[t], join_by, strlen(join_by));
			c = strcmp(tokens[t], join_by);
#if 0
			cout << "comparing '" << tokens[t] << "' with '"
					<< join_by << "' yields " << c << endl;
			for (h = 0; h < (int)strlen(join_by); h++) {
				cout << h << " : " << tokens[t][h] << " : "
						<< join_by[h] << endl;
			}
#endif
			if (c == 0) {
				return j;
			}
		}
	}
	// in case we don't find it, maybe it is because the labels
	//are all encapsulated in \" signs
	char join_by_in_quotes[1000];

	snprintf(join_by_in_quotes, 1000, "\"%s",join_by);
	for (j = 0; j < nb_cols; j++) {
		t = Table[0 * nb_cols + j];
		if (t >= 0) {
			c = strncmp(tokens[t], join_by_in_quotes,
					strlen(join_by_in_quotes));
#if 0
			cout << "comparing '" << tokens[t] << "' with '"
					<< join_by << "' yields " << c << endl;
			for (h = 0; h < (int)strlen(join_by); h++) {
				cout << h << " : " << (int) tokens[t][h] << " : "
						<< (int) join_by[h] << endl;
			}
#endif
			if (c == 0) {
				return j;
			}
		}
	}
	cout << "spreadsheet::find_by_column column '" << join_by << "' not found" << endl;
	cout << "The first row of the table is:" << endl;
	print_table_row_detailed(0, cout);
	//print_table(cout);
	//cout << "by column not found" << endl;
	exit(1);
}

void spreadsheet::tokenize(
		std::string &fname,
	char **&tokens, int &nb_tokens, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int f_vv = (verbose_level >= 2);

	int sz;
	int line_cnt, i; //, r;
	orbiter_kernel_system::file_io Fio;

	if (f_v) {
		cout << "spreadsheet::tokenize file=" << fname << endl;
		cout << "spreadsheet::tokenize verbose_level="
				<< verbose_level << endl;
	}

	sz = Fio.file_size(fname);
	if (f_v) {
		cout << "spreadsheet::tokenize file size " << sz << endl;
	}

	// ToDo: please get rid of all: char *buf; fp.getline(buf, sz, '\n');
	// and replace by: string s; getline(f, s);

	if (f_v) {
		cout << "spreadsheet::tokenize reading file, pass 1 (of 2)" << endl;
	}


	{
		string_tools ST;
		ifstream fp(fname);
		i = 0;
		line_cnt = 0;
		while (true) {



			string s;

			// check getline's own result, not eof() beforehand -- avoids
			// a phantom extra empty line on files ending in a newline
			if (!std::getline(fp, s)) {
				if (f_vv) {
					cout << "eof" << endl;
				}
				break;
			}

			line_cnt++;

			int len;

			len = s.length();

			char *str;
			const char *p_buf;

			str = NEW_char(len + 1);
			strcpy(str, s.c_str());


			p_buf = str;
			if (strncmp(str, "END", 3) == 0) {
				break;
			}


			while (true) {
				if (*p_buf == 0) {
					break;
				}
				if (!ST.s_scan_token_comma_separated(&p_buf, str, verbose_level - 1)) {
					break;
				}

				if (f_vv) {
					cout << "Line " << line_cnt << ", token " << setw(6) << i << " is '"
							<< str << "'" << endl;
				}
				i++;
			}

			FREE_char(str);

			i++; // End of line
		}
	}


	nb_tokens = i;
	if (f_v) {
		cout << "spreadsheet::tokenize nb_tokens = " << nb_tokens << endl;
	}


		//f_vv = true;

	if (f_v) {
		cout << "spreadsheet::tokenize reading file, pass 2 (of 2)" << endl;
	}


	tokens = NEW_pchar(nb_tokens);
	{
		string_tools ST;
		ifstream fp(fname);
		i = 0;
		while (true) {
			if (fp.eof()) {
				break;
			}


			string s;

			std::getline(fp, s);

			int len;

			len = s.length();

			char *str;
			const char *p_buf;

			str = NEW_char(len + 1);
			strcpy(str, s.c_str());



			p_buf = str;
			if (strncmp(str, "END", 3) == 0) {
				break;
			}
			if (f_vv) {
				cout << "read line '" << p_buf << "'" << " i=" << i << endl;
			}


			while (true) {
				if (*p_buf == 0) {
					break;
				}
				if (!ST.s_scan_token_comma_separated(&p_buf, str, verbose_level - 1)) {
					break;
				}
				tokens[i] = NEW_char(strlen(str) + 1);
				strcpy(tokens[i], str);
				if (f_vv) {
					cout << "Token " << setw(6) << i << " is '"
							<< tokens[i] << "'" << endl;
				}
				i++;
			}

		#if 1
			snprintf(str, sz, "END_OF_LINE");
			tokens[i] = NEW_char(strlen(str) + 1);
			strcpy(tokens[i], str);
			if (f_vv) {
				cout << "Token " << setw(6) << i << " is '"
						<< tokens[i] << "'" << endl;
			}
			i++;
		#endif

			FREE_char(str);


		}
	}
}

void spreadsheet::remove_quotes(
		int verbose_level)
{
	int i, j, h, l, t;
	
	for (i = 1; i < nb_rows; i++) {
		for (j = 0; j < nb_cols; j++) {
			t = Table[i * nb_cols + j];
			if (t < 0) {
				continue;
				}
			if (tokens[t][0] == '"') {
				l = strlen(tokens[t]);
				for (h = 1; h < l; h++) {
					tokens[t][h - 1] = tokens[t][h];
					}
				tokens[t][l - 1] = 0;
				}
			l = strlen(tokens[t]);
			if (l && tokens[t][l - 1] == '"') {
				tokens[t][l - 1] = 0;
				}
			}
		}
}

void spreadsheet::remove_rows(
		const char *drop_column,
		const char *drop_label, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	//int f_vv = (verbose_level >= 2);
	int i, j, h, t, idx, nbr, f_delete;

	if (f_v) {
		cout << "spreadsheet::remove_rows" << endl;
		}
	nbr = nb_rows;
	idx = find_by_column(drop_column);
	cout << "drop column is " << idx << endl;
	cout << "drop label is " << drop_label << endl;
	h = 1;
	for (i = 1; i < nb_rows; i++) {
		t = Table[i * nb_cols + idx];
		if (t >= 0 && strcmp(tokens[t], drop_label) == 0) {
			f_delete = true;
			}
		else {
			f_delete = false;
			}
		if (!f_delete) {
			for (j = 0; j < nb_cols; j++) {
				Table[h * nb_cols + j] = Table[i * nb_cols + j];
				}
			h++;
			}
		}
	nb_rows = h;
	if (f_v) {
		cout << "spreadsheet::remove_rows, removed "
				<< nbr - nb_rows << " rows" << endl;
		}
}

void spreadsheet::remove_rows_where_field_is_empty(
		const char *drop_column, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	//int f_vv = (verbose_level >= 2);
	int i, j, h, t, idx, nbr, f_delete;

	if (f_v) {
		cout << "spreadsheet::remove_rows_where_field_is_empty" << endl;
		}
	nbr = nb_rows;
	idx = find_by_column(drop_column);
	cout << "drop column is " << idx << endl;
	h = 1;
	for (i = 1; i < nb_rows; i++) {
		t = Table[i * nb_cols + idx];
		if (t == -1) {
			f_delete = true;
			}
		else if (t >= 0 && strlen(tokens[t]) == 0) {
			f_delete = true;
			}
		else {
			f_delete = false;
			}
		if (!f_delete) {
			for (j = 0; j < nb_cols; j++) {
				Table[h * nb_cols + j] = Table[i * nb_cols + j];
				}
			h++;
			}
		}
	nb_rows = h;
	if (f_v) {
		cout << "spreadsheet::remove_rows_where_field_is_empty, "
				"removed " << nbr - nb_rows << " rows" << endl;
		}
}

void spreadsheet::find_rows(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int f_vv = (verbose_level >= 2);
	int i, cnt;

	if (f_v) {
		cout << "find_rows" << endl;
		}
	cnt = 0;

	for (i = 0; i < nb_tokens; i++) {
		if (strcmp(tokens[i], "END_OF_LINE") == 0) {
			cnt++;
			}
		}
	nb_lines = cnt;
	line_start = NEW_int(nb_lines + 1);
	line_size = NEW_int(nb_lines);

	cnt = 0;

	line_start[cnt] = 0;
	for (i = 0; i < nb_tokens; i++) {
		if (f_vv) {
			cout << "cnt=" << cnt << " i=" << i
					<< " tokens[i]=" << tokens[i] << endl;
			}
		if (strcmp(tokens[i], "END_OF_LINE") == 0) {
			line_size[cnt] = i - line_start[cnt];
			if (f_v) {
				cout << "end of line" << endl;
				}
			cnt++;
			line_start[cnt] = i + 1;
			}
		}
}

void spreadsheet::get_value_double_or_NA(
		int i, int j,
		double &val, int &f_NA)
{
	string str;
	string_tools ST;

	get_string(str, i, j);
	cout << "spreadsheet::get_value_double_or_NA str=" << str << endl;
	if (ST.stringcmp(str, "NA") == 0) {
		val = 0;
		f_NA = true;
	}
	else {
		val = get_double(i, j);
		f_NA = false;
	}
}

std::string spreadsheet::get_entry_ij(
		int i, int j)
{
	int t;
	string str;

	t = Table[i * nb_cols + j];
	if (t == -1) {
		str.assign("");
	}
	else {
		str.assign(tokens[t]);
	}
	return str;
}

void spreadsheet::get_string(
		std::string &str, int i, int j)
{
	int t;
	
	t = Table[i * nb_cols + j];
	if (t == -1) {
		str.assign("");
	}
	else {
		str.assign(tokens[t]);

	}
}

long int spreadsheet::get_lint(
		int i, int j)
{
	string str;
	long int a;
	string_tools ST;

	get_string(str, i, j);

	a = ST.strtolint(str);

	return a;
}

double spreadsheet::get_double(
		int i, int j)
{
	string str;
	double a;
	string_tools ST;

	get_string(str, i, j);
	a = ST.strtof(str);
	return a;
}

void spreadsheet::join_with(
		spreadsheet *S2,
		int by1, int by2, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int f_vv = (verbose_level >= 2);
	int f_v3 = (verbose_level >= 3);
	int j1, j2, t1, t2;
	int i1, i2;
	char *label2;
	int tt1, tt2;
	int f_need_to_add;
	string_tools ST;


	if (f_v) {
		cout << "spreadsheet::join_with" << endl;
		cout << "spreadsheet::join_with verbose_level=" << verbose_level << endl;
	}

	if (f_vv) {
		cout << "spreadsheet::join_with by1=" << by1 << " by2=" << by2 << endl;
	}



	if (f_vv) {
		cout << "spreadsheet::join_with step 1" << endl;
	}

	for (i2 = 1; i2 < S2->nb_rows; i2++) {
		if (f_vv) {
			cout << "spreadsheet::join_with i2=" << i2 << endl;
		}
		char *T2;
		t2 = S2->Table[i2 * S2->nb_cols + by2];
		if (t2 == -1) {
			continue;
		}
		T2 = S2->tokens[t2];
		if (strlen(T2) == 0) {
			continue;
		}
		if (f_vv) {
			cout << "spreadsheet::join_with looking for " << T2 << endl;
		}
		for (i1 = 1; i1 < nb_rows; i1++) {
			if (Table[i1 * nb_cols + by1] == -1) {
				continue;
			}
			//cout << "i1=" << i1 << " label="
			//<< tokens[Table[i1 * nb_cols + by1]] << endl;
			if (false) {
				cout << "spreadsheet::join_with before ST.strcmp_with_or_without" << endl;
			}
			if (ST.strcmp_with_or_without(
					tokens[Table[i1 * nb_cols + by1]], T2) == 0) {
				break;
			}
		}
		if (i1 == nb_rows) {
			if (f_vv) {
				cout << "spreadsheet::join_with adding a row corresponding to " << T2 << endl;
			}
			reallocate_table_add_row();
			add_token(T2);
			Table[i1 * nb_cols + by1] = nb_tokens - 1;
		}
	}

	if (f_vv) {
		cout << "spreadsheet::join_with step 2" << endl;
	}


	for (j2 = 0; j2 < S2->nb_cols; j2++) {
		if (f_vv) {
			cout << "spreadsheet::join_with j2=" << j2 << endl;
		}
		if (j2 == by2) {
			continue;
		}
		t2 = S2->Table[j2];
		if (t2 == -1) {
			continue;
		}
		if (f_vv) {
			cout << "spreadsheet::join_with joining column " << S2->tokens[t2] << endl;
		}

		for (j1 = 0; j1 < nb_cols; j1++) {
			if (j1 == by1) {
				continue;
			}
			t1 = Table[j1];
			if (t1 == -1) {
				continue;
			}
			if (ST.strcmp_with_or_without(tokens[t1], S2->tokens[t2]) == 0) {
				break;
			}
		}
		if (j1 == nb_cols) {
			// reallocate Table
			cout << "spreadsheet::join_with reallocating table" << endl;
			reallocate_table();
			cout << "spreadsheet::join_with reallocating table done" << endl;
			add_token(S2->tokens[t2]);
			Table[0 * nb_cols + j1] = nb_tokens - 1;
			cout << "spreadsheet::join_with added token " << S2->tokens[t2]
				<< " as a column heading" << endl;
 		}
		t1 = Table[j1];

		if (f_vv) {
			cout << "spreadsheet::join_with joining columns " << tokens[t1] << " and "
					<< S2->tokens[t2] << endl;
		}
		
		for (i2 = 1; i2 < S2->nb_rows; i2++) {
			if (f_v3) {
				cout << "spreadsheet::join_with i2=" << i2 << endl;
			}
			tt2 = S2->Table[i2 * S2->nb_cols + j2];
			if (f_v3) {
				cout << "spreadsheet::join_with tt2=" << tt2 << endl;
			}
			if (tt2 == -1) {
				continue;
			}
			if (S2->Table[i2 * S2->nb_cols + by2] == -1) {
				continue;
			}
			label2 = S2->tokens[S2->Table[i2 * S2->nb_cols + by2]];
			if (f_v3) {
				cout << "spreadsheet::join_with label2='" << label2 << "'" << endl;
			}
			for (i1 = 1; i1 < nb_rows; i1++) {
				if (Table[i1 * nb_cols + by1] == -1) {
					continue;
				}
				//cout << "i1=" << i1 << " label="
				//<< tokens[Table[i1 * nb_cols + by1]] << endl;
				if (ST.strcmp_with_or_without(
						tokens[Table[i1 * nb_cols + by1]], label2) == 0) {
					break;
				}
			}
			if (i1 == nb_rows) {
				cout << "spreadsheet::join_with entry " << label2 << " not found in "
						"first table" << endl;
				f_need_to_add = false;
				//exit(1);
				//reallocate_table_add_row();
				//Table[i1 * nb_cols + by1] =
				//S2->Table[i2 * S2->nb_cols + by2];
				//exit(1);
			}
			else {
				cout << "spreadsheet::join_with label2 " << label2 << " found in row "
						<< i1 << " in first table" << endl;
				tt1 = Table[i1 * nb_cols + j1];
				f_need_to_add = true;
				if (tt1 >= 0) {
					if (f_v3) {
						cout << "spreadsheet::join_with i1=" << i1 << " i2=" << i2 << " we have "
								<< tokens[tt1] << " vs "
								<< S2->tokens[tt2] << endl;
					}
					if (ST.strcmp_with_or_without(tokens[tt1],
							S2->tokens[tt2]) == 0) {
						f_need_to_add = false;
					}
				}
			}
			if (f_v3) {
				cout << "spreadsheet::join_with f_need_to_add=" << f_need_to_add << endl;
			}
			if (f_need_to_add) {
				if (f_v3) {
					cout << "spreadsheet::join_with adding token " << S2->tokens[tt2] << endl;
				}
				add_token(S2->tokens[tt2]);
				Table[i1 * nb_cols + j1] = nb_tokens - 1;
				if (f_v3) {
					cout << "spreadsheet::join_with added token " << S2->tokens[tt2]
						<< " check: " << tokens[Table[i1 * nb_cols + j1]]
						<< endl;
				}
			}
			else {
				if (f_v3) {
					cout << "spreadsheet::join_with no need to add" << endl;
				}
			}
		} // next i2
	}
	if (f_v) {
		cout << "spreadsheet::join_with done" << endl;
	}
}

void spreadsheet::patch_with(
		spreadsheet *S2, char *join_by)
{
	int by1;
	int t0, t1, /*t2,*/ t3;
	int i1, i2;
	int what_idx;
	int nb_patch = 0;


	by1 = find_by_column(join_by);

	cout << "spreadsheet::patch_with by1=" << by1 << endl;
	cout << "spreadsheet::patch_with S2->nb_rows=" << S2->nb_rows << endl;



	for (i2 = 1; i2 < S2->nb_rows; i2++) {
		char *what;
		char *who;
		char *patch_value;
		t0 = S2->Table[i2 * S2->nb_cols + 0];
		t1 = S2->Table[i2 * S2->nb_cols + 1];
		//t2 = S2->Table[i2 * S2->nb_cols + 2];
		t3 = S2->Table[i2 * S2->nb_cols + 3];
		if (t0 == -1) {
			continue;
		}
		what = S2->tokens[t0];
		if (strlen(what) == 0) {
			continue;
		}
		if (strcmp(what, "-1") == 0) {
			break;
		}
		who = S2->tokens[t1];
		if (strlen(who) == 0) {
			continue;
		}
		patch_value = S2->tokens[t3];

		for (i1 = 1; i1 < nb_rows; i1++) {
			if (Table[i1 * nb_cols + by1] == -1) {
				continue;
			}
			//cout << "i1=" << i1 << " label="
			//<< tokens[Table[i1 * nb_cols + by1]] << endl;
			if (strcmp(tokens[Table[i1 * nb_cols + by1]], who) == 0) {
				break;
			}
		}
		if (i1 == nb_rows) {
			cout << "spreadsheet::patch_with Did not find " << who
					<< " in first table" << endl;
		}
		else {
			what_idx = find_by_column(what);
			add_token(patch_value);
			Table[i1 * nb_cols + what_idx] = nb_tokens - 1;
			cout << "patch " << nb_patch << " applied, " << who
					<< " now has " << patch_value << " in " << what << endl;
			nb_patch++;
		}
	}
	cout << "spreadsheet::patch_with applied " << nb_patch
			<< " patches" << endl;

}

void spreadsheet::compare_columns(
		std::string &col1_label, std::string &col2_label,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "spreadsheet::read_csv_file_and_compare_columns" << endl;
	}

	int idx1, idx2;
	int i;
	data_structures::string_tools ST;

	vector<int> Idx;

	idx1 = find_column(col1_label);
	idx2 = find_column(col2_label);

	for (i = 0; i < nb_rows; i++) {
		string s1, s2;

		get_string(s1, i, idx1);
		get_string(s2, i, idx2);
		if (ST.compare_string_string(s1, s2)) {
			Idx.push_back(i);
		}
	}

	int h, row;
	int f_enclose_in_parentheses = false;

	for (h = 0; h < Idx.size(); h++) {
		row = Idx[h];
		print_table_row(
					row, f_enclose_in_parentheses,
					cout);
	}

	if (f_v) {
		cout << "spreadsheet::read_csv_file_and_compare_columns done" << endl;
	}
}

void spreadsheet::stringify(
		std::string *&Header_rows, std::string *&Header_cols, std::string *&T,
		int &nb_r, int &nb_c,
		int verbose_level)
// Header_rows[nb_r]
// Header_cols[nb_c]
// T[nb_r * nb_c]
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "spreadsheet::stringify" << endl;
	}


	nb_r = nb_rows - 1;
	nb_c = nb_cols - 1;
	Header_rows = new string[nb_r];
	Header_cols = new string[nb_c];
	T = new string[nb_r * nb_c];

	int i, j;

	T = new string[nb_r * nb_c];

	for (i = 0; i < nb_r; i++) {

		string s;

		get_string(s, i + 1, 0);

		Header_rows[i] = s;
	}

	for (j = 0; j < nb_c; j++) {

		string s;

		get_string(s, 0, j + 1);

		Header_cols[j] = s;
	}

	for (i = 0; i < nb_r; i++) {
		for (j = 0; j < nb_c; j++) {

			string s;

			get_string(s, i + 1, j + 1);

			T[i * nb_c + j] = s;
		}
	}

	if (f_v) {
		cout << "spreadsheet::stringify done" << endl;
	}
}



void spreadsheet::stringify_but_keep_first_column(
		std::string *&Header_rows, std::string *&Header_cols, std::string *&T,
		int &nb_r, int &nb_c,
		int verbose_level)
// Header_rows[nb_r]
// Header_cols[nb_c]
// T[nb_r * nb_c]
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "spreadsheet::stringify_but_keep_first_column" << endl;
	}


	nb_r = nb_rows - 1;
	nb_c = nb_cols;
	Header_rows = new string[nb_r];
	Header_cols = new string[nb_c];
	T = new string[nb_r * nb_c];

	int i, j;

	T = new string[nb_r * nb_c];

	for (i = 0; i < nb_r; i++) {

		string s;

		get_string(s, i + 1, 0);

		Header_rows[i] = s;
	}

	for (j = 0; j < nb_c; j++) {

		string s;

		get_string(s, 0, j);

		Header_cols[j] = s;
	}

	for (i = 0; i < nb_r; i++) {
		for (j = 0; j < nb_c; j++) {

			string s;

			get_string(s, i + 1, j);

			T[i * nb_c + j] = s;
		}
	}

	if (f_v) {
		cout << "spreadsheet::stringify_but_keep_first_column done" << endl;
	}
}



//





}}}}


