function bspline_terms = bspline_2D(X,min_x,max_x,Y,min_y,max_y,degree_x,degree_y)
    % damon dec 2023
    % alternative to cheby_poly_2D using a cubic bspline basis

    N = size(X,1);

    if N ~= size(Y,1) || size(X,2) > 1 || size(Y,2) > 1
       error('X and Y must be column vectors of the same length') 
    end    

    % initialize bspline terms matrix
    bspline_terms = zeros(N,(degree_x+3)*(degree_y+3));

    % forming the knots could be something that we need to pay 
    % close attention to. Can make a big difference. newknt and 
    % optknt could be useful. For now, start with equispaced
    knotvec_x = linspace(min_x,max_x,degree_x+1);
    knotvec_y = linspace(min_y,max_y,degree_y+1);

    % get the 1D basis function matrices
    basis_x = BsplineBasis3(knotvec_x',X);
    basis_y = BsplineBasis3(knotvec_y',Y);

    % tensor product to obtain the 2D basis functions
    for j = 1:N
        bspline_terms(j,:) = vec(basis_x(j,:)'*basis_y(j,:))';
    end
end