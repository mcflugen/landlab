cimport cython
from libc.stdlib cimport free
from libc.stdlib cimport malloc

# https://cython.readthedocs.io/en/stable/src/userguide/fusedtypes.html
ctypedef fused id_t:
    cython.integral
    long long


ctypedef fused float_or_int:
    cython.integral
    long long
    cython.floating


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
cpdef int _propagate_downstream(
    const id_t [::1] receivers,
    const id_t [::1] nodes,
    const float_or_int [::1] values,
    float_or_int [::1] out,
) noexcept nogil:
    cdef Py_ssize_t n_nodes = len(receivers)
    cdef Py_ssize_t n_walks = len(nodes)
    cdef Py_ssize_t node
    cdef Py_ssize_t walk
    cdef float_or_int value
    cdef Py_ssize_t * visited = <Py_ssize_t*>malloc(n_nodes * sizeof(Py_ssize_t))

    if visited == NULL:
        return 1

    try:
        for node in range(n_nodes):
            visited[node] = -1

        for walk in range(n_walks):
            node = nodes[walk]
            value = values[walk]

            while True:
                if visited[node] == walk:
                    return 2
                visited[node] = walk

                out[node] = out[node] + value
                if receivers[node] == node:
                    break

                node = receivers[node]
    finally:
        free(visited)

    return 0


@cython.boundscheck(False)
cpdef _add_to_stack(
    long l,
    long j,
    id_t [:] s,
    id_t [:] delta,
    id_t [:] donors,
):
    """
    Adds node l to the stack and increments the current index (j).
    """
    cdef int m, n, delta_l, delta_lplus1

    s[j] = l
    j += 1
    delta_l = delta[l]
    delta_lplus1 = delta[l+1]

    for n in range(delta_l, delta_lplus1):
        m = donors[n]
        if m != l:
            j = _add_to_stack(m, j, s, delta, donors)

    return j


@cython.boundscheck(False)
cpdef _accumulate_to_n(
    long size,
    long q,
    id_t [:] s,
    id_t [:, :] r,
    cython.floating [:, :] p,
    cython.floating [:] drainage_area,
    cython.floating [:] discharge,
):
    """
    Accumulates drainage area and discharge, permitting transmission losses.
    """
    cdef int donor, recvr, i, v
    cdef float accum, proportion

    # Iterate backward through the list, which means we work from upstream to
    # downstream.
    for i in range(size - 1, -1, -1):
        donor = s[i]
        for v in range(q):
            recvr = r[donor, v]
            proportion = p[donor, v]
            if proportion > 0.:
                if donor != recvr:
                    drainage_area[recvr] += proportion*drainage_area[donor]
                    accum = discharge[recvr] + proportion*discharge[donor]
                    if accum < 0.:
                        accum = 0.
                    discharge[recvr] = accum


@cython.boundscheck(False)
cpdef _accumulate_bw(
    long size,
    id_t [:] s,
    id_t [:] r,
    cython.floating [:] drainage_area,
    cython.floating [:] discharge,
):
    """
    Accumulates drainage area and discharge, permitting transmission losses.
    """
    cdef int donor, recvr, i
    cdef float accum

    # Iterate backward through the list, which means we work from upstream to
    # downstream.
    for i in range(size - 1, -1, -1):
        donor = s[i]
        recvr = r[donor]
        if donor != recvr:
            drainage_area[recvr] += drainage_area[donor]
            accum = discharge[recvr] + discharge[donor]
            if accum < 0.:
                accum = 0.
            discharge[recvr] = accum


@cython.boundscheck(False)
cpdef _make_donors(
    long size,
    id_t [:] w,
    id_t [:] D,
    id_t [:] delta,
    id_t [:] r,
):
    """Determines number of donors"""
    cdef int ri, i
    for i in range(size):
        ri = r[i]
        D[delta[ri] + w[ri]] = i
        w[ri] += 1


@cython.boundscheck(False)
cpdef _make_donors_to_n(
    long size,
    long q,
    id_t [:] w,
    id_t [:] D,
    id_t [:] delta,
    id_t [:, :] r,
    cython.floating [:, :] p,
):
    """Determines number of donors for route to n"""
    cdef int ri, i, v, ind
    for v in range(q):
        for i in range(size):
            ri = r[i, v]
            if p[i, v] > 0:
                ind = delta[ri] + w[ri]
                D[ind] = i
                w[ri] += 1
